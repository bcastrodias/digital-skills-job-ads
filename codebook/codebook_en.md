# Annotation codebook for job ads (English translation)

Version of 1 December 2026. It consolidates the rules of the annotation form. The annotators and the model received the Portuguese text (`codebook_pt.md`). This translation is provided for readers; the names of the levels and the quoted expressions are given in English with the Portuguese original in parentheses where the wording matters.

## How to annotate

For each ad, read the title and the description and answer four questions. There is also an optional comment field.

| Question | What to answer |
| --- | --- |
| 1. Highest level of digital use | One of five options, from "No digital requirement" to "Development" |
| 2. Digital skills mentioned | The terms of the ad, copied, separated by semicolons |
| 3. Is the main function an IT function? | Yes or no |
| 4. Occupational area | One of ten options |

General rules:

- **Judge only what the text says.** Do not infer tools from the job title.
- **What counts is what the ad asks of the person hired**, as a requirement or as an advantage.
- **Ignore the standard text of the job board** and the name of the professional area. "Área e especialização profissional: Informática" (professional area and specialisation: informatics) is a label of the site, not a skill.
- **Annotate alone.** Do not consult other people, AI models or annotations already made.
- **When in doubt, decide by the closest rule** and record the doubt in the comment.

## Question 1: highest level of digital use

Mark the level of the most demanding skill that the ad mentions. The levels are in ascending order.

| Level | When to mark | Examples |
| --- | --- | --- |
| No digital requirement (Sem exigência digital) | The ad asks for no digital tool or skill | An ad that describes only manual tasks or in-person service |
| Computer literacy (Letramento computacional) | Only communication and basic digital tools used at work. No office suite, spreadsheets or use of systems | E-mail, WhatsApp, Teams, online meetings or classes, internet, a simple mobile app |
| Office (Escritório) | Office suite, spreadsheets or basic computer skills; or use of systems in routine work (entering, checking, consulting, recording) | Word, Excel at any level, PowerPoint, Google Workspace, Microsoft 365, SharePoint; internal systems and systems of the client, the courts or public bodies; ERP, CRM, work-order system, dialler, recruitment systems |
| Specialised (Especializado) | Some specialised technology, in addition to or in place of office tools, without building software | Power BI and other BI tools; a corporate system that is required or is the central platform of the job; AutoCAD, Revit, GIS; Premiere, After Effects, Photoshop; Meta Ads, Google Ads, Analytics; configuring or programming PLCs, computer networks, IP CCTV; technical support for hardware and software; basic SQL in support of a technical function |
| Development (Desenvolvimento) | Building or maintaining software, data or infrastructure | Programming (Python and others); SQL as the central tool of the job; databases, data modelling, ETL, APIs, software architecture, cloud, CI/CD, software testing |

### Tie-breaking rule

The most demanding skill decides.

- Advanced Excel alone = Office.
- Excel + Power BI = Specialised.
- Using a system in routine work = Office.
- A system that is required, or that is the central platform of the job = Specialised.

### Named systems: when they rise to Specialised

A corporate system mentioned by name (SAP, Protheus, Salesforce) stays in Office, except in two cases:

- **It comes with a strong word.** The strong words are only these: essential (essencial), indispensable (indispensável), imperative (imprescindível), mandatory (obrigatório), mastery (domínio), advanced (avançado), proven experience (experiência comprovada).
- **It is the central platform of the job.** Examples: SAP with modules, contracts analysed in Salesforce, system parametrisation.

"Knowledge" (conhecimento), "experience" (experiência), "familiarity" (vivência), "notions" (noções), "desirable" (desejável), "an advantage" (diferencial) or the name without qualification = Office.

### What does not count

| Situation | Rule |
| --- | --- |
| Contact channel | WhatsApp, e-mail or telephone mentioned only for applying or for contacting the company do not count. They count when the person will use them at work, as in serving customers by WhatsApp |
| Benefit or infrastructure | A company laptop or mobile phone, internet for home office and allowances do not count. A tool that the company offers for the work ("our own CRM to manage your customers") counts as use of a system: Office |
| Unnamed system | It counts as Office when the text mentions a digital medium: system, software, application, portal, platform, spreadsheet. An activity with no digital medium mentioned ("record activities", "enter invoices", "control work orders", "prepare reports") does not count |
| Electronic equipment | Operating measurement or diagnostic equipment (automotive scanner, fibre meter, scale, reader) does not count. Trackers and telemetry follow the rule for systems: routine use = Office; required by name = Specialised. Configuring or programming equipment and networks = Specialised |
| Method or notation without a tool | BPMN, Scrum, indicators and "data analysis" with no tool mentioned do not count by themselves |

## Question 2: digital skills mentioned

List the digital tools and skills that the ad mentions, separated by semicolons. Example: `Excel; SAP; e-mail`. Leave empty if there is none.

- **Copy the terms as they appear in the ad.** Do not translate or normalise: "sistemas ERP" and "Senior Mega ERP" stay separate.
- **Include the basic ones used at work:** e-mail, WhatsApp, Teams.
- **Include electronic tax obligations mentioned by name:** SPED, eSocial, NF-e and the others of rule 12.
- **Do not copy activities with no digital medium mentioned:** "controls", "reports".
- **Do not copy personal characteristics.**

## Question 3: is the main function an IT function?

Mark "yes" when the main function is to develop, maintain, support or operate systems, software, data, networks or technology infrastructure.

Using technology, even in a specialised way, does not make the job an IT job. An ad can be "Specialised" in Question 1 and not be an IT job.

| IT | Not IT |
| --- | --- |
| Developer | Tax assistant who uses an ERP |
| Systems analyst | Financial analyst who uses Power BI |
| Support technician, help desk | Fibre installer (physical installation) |
| Data or BI analyst, when the data tool is the centre of the work | Designer |
| Network administrator | Social media |
| Programming teacher | Seller of technology products |

## Question 4: occupational area

Mark the area of the work that the person will do.

| Area | Who belongs |
| --- | --- |
| Health and care | Physicians, nursing, health technicians, carers, pharmacy |
| Legal and social | Lawyers, social workers, psychologists, legal assistants |
| Education | Teachers, instructors, monitors, education assistants |
| Science, engineering and technology | Engineers, IT professionals and technicians, laboratory and engineering technicians |
| Business, administration and finance | Administration, finance, accounting, HR, administrative support, managers |
| Commerce, sales and marketing | Salespeople, representatives, telemarketing operators, marketing |
| Personal services, food, cleaning and security | Kitchen, waiting staff, cleaning, reception, surveillance, beauty, hospitality |
| Industry, construction, maintenance and transport | Production, machine operators, construction, maintenance, drivers, logistics, stock and warehouse |
| Communication, culture and arts | Journalists, designers, photographers, cultural production, communication |
| Occupation not identifiable | The ad does not say what the work is: talent pool, "several vacancies", a vacancy for people with disabilities with no function stated, text only about the company |

Two criteria:

- **The area follows the function, not the sector of the company.** A hospital cleaning assistant is "Personal services, food, cleaning and security", not "Health and care".
- **"Occupation not identifiable" is an exception.** Use it only when there is no way of knowing the work. A vague title with tasks described does not count: judge by the tasks.

## Boundary cases

Twelve rules settle the most common doubts of Question 1. The numbering is that of the form.

| No. | Situation | Decision |
| --- | --- | --- |
| 1 | "Knowledge of" a named system, among the requirements, with no strong word | Office. It rises only with a strong word or if it is the central platform |
| 2 | Tool mentioned as "desirable" or "an advantage" | Corporate system (ERP, CRM, payroll, legal, recruitment) = Office. Specialised tool (Power BI, AutoCAD, Photoshop) = Specialised |
| 3 | App, "online" service, teleconference | App or communication channel = Computer literacy. App or system in which the person records or consults work data = Office |
| 4 | Notions of programming or VBA in a function that is not an IT function | As support or an advantage = Specialised. Development only when programming is a requirement or a central activity |
| 5 | Generic "digital technologies", "microinformática" or "informática" (computer skills) | Office. Support or maintenance of hardware and software = Specialised |
| 6 | Marketing and social networks | Paid traffic and online advertising campaigns = Specialised, even with no platform mentioned. Posting on social networks, a website or a marketplace = Office. Creating artwork or banners with no tool mentioned does not count |
| 7 | Teacher | The subject decides. If the name of the subject is vague, the course decides |
| 8 | Ad with no description of its own, only the text of the site | No digital requirement, with a comment |
| 9 | Excel | Features of Excel itself (formulas, VLOOKUP, pivot table, macros) = Office. VBA, Power Query or Power Pivot mentioned by name = Specialised |
| 10 | Strong words | Only these make a named system rise: essential, indispensable, imperative, mandatory, mastery, advanced, proven experience |
| 11 | Electronic security (CCTV, alarms, access control) | Installing, configuring or maintaining = Specialised. Operating or monitoring = Office. An ad that only says that the site has cameras does not count |
| 12 | Electronic tax obligations mentioned by name | They count as a named system: copy them among the skills and apply rules 1 and 10. "Ancillary obligations" (obrigações acessórias) or "tax routines" (rotinas fiscais) with no name follow the rule of the unnamed system |

Rule 12 applies to: SPED, EFD, ECD, ECF, DCTF/DCTFWeb, eSocial, EFD-Reinf, NF-e, NFS-e, CT-e, MDF-e, GIA, DIRF, PGDAS, Sintegra.

### Teacher of a digital subject

Whoever teaches a digital subject has to master it.

- Teaching programming or systems development = Development.
- Teaching a specialised digital tool or area (digital graphic design, BI, CAD) = Specialised.
- If the subject is not clearly digital, only the tools mentioned count.

## Comment and doubts

The comment is optional and serves to record boundary doubts. Example: "system mentioned without saying whether it is required".

- **Write the doubt and the rule you used.** This allows the case to be reviewed later without reading the ad again.
- **Do not discuss a specific ad with another annotator.** The comparison between independent annotations is what measures the quality of the codebook.
- **A doubt about the rule, not about the ad.** When asking the coordination for clarification, describe the situation in general terms, without pasting the ad.
- **A case that no rule covers:** apply the closest rule, mark the level it gives and describe the case in the comment.
