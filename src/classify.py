"""First stage: the LLM reads one ad and returns a level and the skills as written.

Paper Section 4.2 and Appendix B (Table B1). The system prompt is the annotators' codebook
(``prompt.py``). The request is fixed to limit the variation between runs: temperature 0,
reasoning disabled, at most 1,000 output tokens and, when the endpoint is a routing API,
one inference provider pinned with fallback disabled. The parameters are read from
``config/model.json``.

THIS SCRIPT CALLS A PAID API. The endpoint, the key and the provider come from the
environment (see ``.env.example``):

    LABOURDRIFT_API_BASE   base URL of an OpenAI-compatible endpoint that serves the model
    LABOURDRIFT_API_KEY    key for that endpoint
    LABOURDRIFT_PROVIDER   optional: the single inference provider to pin

Input: a CSV with the columns ``vacancy_id, title, company, description``.
Output: one JSON line per ad, appended to the output file:

    {"vacancy_id": ..., "level": ..., "skills": "a; b; c", "provider": ...,
     "input_tokens": ..., "output_tokens": ..., "error": ""}

The run can be resumed: ads already answered without error are skipped. Ads are processed
in a fixed random order, so if the run stops at the cost ceiling, what was done is a random
sample of the input.

Usage, from the repository root:

    python src/classify.py data/census/ads.csv data/census/model_output.jsonl --max-usd 60
    python src/classify.py data/gold/gold_ads_500.csv my_run_500.jsonl

Ads with a description of 200 characters or fewer, or whose description says that the ad
is no longer available, are not sent (``--keep-all`` disables this filter).
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import paths
import prompt

SETTINGS = json.loads((paths.CONFIG / "model.json").read_text(encoding="utf-8"))
MODEL = SETTINGS["model"]
PRICE_IN = SETTINGS["price_usd_per_million_tokens"]["input"]
PRICE_OUT = SETTINGS["price_usd_per_million_tokens"]["output"]
MAX_ATTEMPTS = 4
ORDER_SEED = 20261223                      # seed of the processing order
EXPIRED_MARK = "não está mais disponível"  # "is no longer available": the ad page had expired


def extra_body():
    """Request fields beyond the standard chat-completion ones."""
    body = {"reasoning": {"enabled": SETTINGS["reasoning_enabled"]}}
    provider = os.getenv("LABOURDRIFT_PROVIDER", "").strip()
    if provider:
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    return body


EXTRA_BODY = extra_body()


def client():
    """OpenAI-compatible client configured from the environment."""
    from openai import OpenAI

    env_file = paths.ROOT / ".env"
    if env_file.exists():                       # optional convenience; no dependency on python-dotenv
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())
    missing = [name for name in ("LABOURDRIFT_API_BASE", "LABOURDRIFT_API_KEY") if not os.getenv(name)]
    if missing:
        raise SystemExit(f"Set the environment variables {', '.join(missing)} (see .env.example).")
    EXTRA_BODY.clear()
    EXTRA_BODY.update(extra_body())             # the provider may have come from .env
    return OpenAI(api_key=os.environ["LABOURDRIFT_API_KEY"], base_url=os.environ["LABOURDRIFT_API_BASE"], timeout=120)


def call(api, ad):
    """Classify one ad. ``ad`` needs the attributes vacancy_id, title, company, description.

    The answer must be a JSON object whose ``nivel`` (level) is one of the five level names;
    anything else counts as a failure and is retried, with a growing pause, up to four
    times. Only the level and the list of skills are kept from the answer: any other field
    or any text around the JSON object is discarded.
    """
    error = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = api.chat.completions.create(
                model=MODEL,
                temperature=SETTINGS["temperature"],
                max_tokens=SETTINGS["max_tokens"],
                extra_body=EXTRA_BODY,
                messages=[
                    {"role": "system", "content": prompt.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt.user_message(
                        ad.title, ad.company, ad.description, SETTINGS["description_character_limit"])},
                ],
            )
            answer = json.loads(re.search(r"\{.*\}", response.choices[0].message.content, re.S).group(0))
            if answer.get("nivel") not in paths.LEVELS:
                raise ValueError(f"invalid level: {answer.get('nivel')}")
            return {
                "vacancy_id": str(ad.vacancy_id),
                "level": answer["nivel"],
                "skills": "; ".join(map(str, answer.get("habilidades", []))),
                "provider": getattr(response, "provider", ""),
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001  (network, rate limit, malformed answer: all retried)
            error = str(exc)[:200]
            time.sleep(2 * (attempt + 1))
    return {"vacancy_id": str(ad.vacancy_id), "level": "", "skills": "", "provider": "",
            "input_tokens": 0, "output_tokens": 0, "error": error}


def cost_usd(record):
    return (record["input_tokens"] * PRICE_IN + record["output_tokens"] * PRICE_OUT) / 1e6


def read_model_output(path):
    """Load a JSONL written by this script: valid answers only, last answer per ad."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Model output not found: {path} (see README).")
    output = pd.read_json(path, lines=True, dtype=False)
    output = output[output["error"] == ""].drop_duplicates("vacancy_id", keep="last")
    output["vacancy_id"] = output["vacancy_id"].astype(str)
    return output


def already_done(path):
    """Ids answered without error and the amount already spent, for resuming a run."""
    done, spent = set(), 0.0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            spent += cost_usd(record)
            if not record["error"]:
                done.add(str(record["vacancy_id"]))
    return done, spent


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ads", type=Path, help="CSV with vacancy_id, title, company, description")
    parser.add_argument("output", type=Path, help="JSONL to append to")
    parser.add_argument("--max-usd", type=float, default=5.0, help="stop when this run has cost this much (default 5)")
    parser.add_argument("--max-ads", type=int, default=None, help="process at most this many ads")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--keep-all", action="store_true", help="do not drop short or expired ads")
    args = parser.parse_args()

    ads = pd.read_csv(args.ads, dtype=str, low_memory=False).fillna("").drop_duplicates("vacancy_id")
    if "company" not in ads.columns:
        ads["company"] = ""
    if not args.keep_all:
        ads = ads[(ads["description"].str.len() > 200) & ~ads["description"].str.contains(EXPIRED_MARK, case=False)]
    done, spent_before = already_done(args.output)
    queue = ads[~ads["vacancy_id"].isin(done)].sample(frac=1, random_state=ORDER_SEED)
    if args.max_ads:
        queue = queue.head(args.max_ads)
    print(f"valid ads {len(ads):,} | already done {len(done):,} | to do {len(queue):,} | "
          f"spent so far US$ {spent_before:.2f} | ceiling US$ {args.max_usd}", flush=True)

    api = client()
    lock = threading.Lock()
    state = {"calls": 0, "spent": spent_before, "stop": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:

        def process(ad):
            if state["stop"]:
                return
            record = call(api, ad)
            with lock:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                state["spent"] += cost_usd(record)
                state["calls"] += 1
                if state["calls"] % 500 == 0:
                    handle.flush()
                    print(f"{state['calls']:,} done | US$ {state['spent']:.2f}", flush=True)
                if state["spent"] > args.max_usd:
                    state["stop"] = True

        with ThreadPoolExecutor(args.threads) as pool:
            list(pool.map(process, queue.itertuples()))
    print(f"finished: {state['calls']:,} calls | spent US$ {state['spent']:.2f} | "
          f"stopped at the ceiling: {state['stop']}", flush=True)


if __name__ == "__main__":
    main()
