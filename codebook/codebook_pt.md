# Codebook de anotação das vagas

Versão de 01/12/2026. Consolida as regras do formulário de anotação.

## Como anotar

Para cada anúncio, leia o título e a descrição e responda a quatro perguntas. Há ainda um campo opcional de observação.

| Pergunta | O que responder |
| --- | --- |
| 1. Nível mais alto de uso digital | Uma de cinco opções, de "Sem exigência digital" a "Desenvolvimento" |
| 2. Habilidades digitais citadas | Os termos do anúncio, copiados, separados por ponto e vírgula |
| 3. A função principal é de TI? | Sim ou não |
| 4. Área da ocupação | Uma de dez opções |

Regras gerais:

- **Julgue apenas o que o texto diz.** Não deduza ferramentas pelo título do cargo.
- **Conta o que a vaga pede da pessoa contratada**, como requisito ou como diferencial.
- **Ignore o texto padrão do site de vagas** e o nome da área profissional. "Área e especialização profissional: Informática" é um rótulo do site, não uma habilidade.
- **Anote sozinho.** Não consulte outras pessoas, modelos de IA nem anotações já feitas.
- **Na dúvida, decida pela regra mais próxima** e registre a dúvida na observação.

## Pergunta 1: nível mais alto de uso digital

Marque o nível da habilidade mais exigente que o anúncio cita. Os níveis estão em ordem crescente.

| Nível | Quando marcar | Exemplos |
| --- | --- | --- |
| Sem exigência digital | A vaga não pede nenhuma ferramenta ou habilidade digital | Anúncio que só descreve tarefas manuais ou atendimento presencial |
| Letramento computacional | Só comunicação e ferramentas digitais básicas usadas no trabalho. Não pede pacote Office, planilhas nem uso de sistemas | E-mail, WhatsApp, Teams, reuniões ou aulas online, internet, aplicativo simples no celular |
| Escritório | Pacote Office, planilhas ou informática básica; ou uso de sistemas nas rotinas (lançar, conferir, consultar, registrar) | Word, Excel em qualquer nível, PowerPoint, Google Workspace, Microsoft 365, SharePoint; sistemas internos, do cliente, do judiciário ou de órgãos públicos; ERP, CRM, sistema de ordens de serviço, discador, sistemas de recrutamento |
| Especializado | Alguma tecnologia especializada, além ou no lugar das ferramentas de escritório, sem construir software | Power BI e outras ferramentas de BI; sistema corporativo exigido ou plataforma central do trabalho; AutoCAD, Revit, GIS; Premiere, After Effects, Photoshop; Meta Ads, Google Ads, Analytics; configurar ou programar CLP, redes de computadores, CFTV IP; suporte técnico de hardware e software; SQL básico como apoio a uma função técnica |
| Desenvolvimento | Construir ou manter software, dados ou infraestrutura | Programação (Python e outras); SQL como ferramenta central do trabalho; bancos de dados, modelagem de dados, ETL, APIs, arquitetura de software, nuvem, CI/CD, testes de software |

### Regra de desempate

Vale a habilidade mais exigente.

- Excel avançado sozinho = Escritório.
- Excel + Power BI = Especializado.
- Usar um sistema na rotina = Escritório.
- Sistema exigido, ou que é a plataforma central do trabalho = Especializado.

### Sistemas com nome: quando sobem para Especializado

Um sistema corporativo citado pelo nome (SAP, Protheus, Salesforce) fica em Escritório, salvo em dois casos:

- **Vem com palavra forte.** As palavras fortes são só estas: essencial, indispensável, imprescindível, obrigatório, domínio, avançado, experiência comprovada.
- **É a plataforma central do trabalho.** Exemplos: SAP com módulos, contratos analisados no Salesforce, parametrização de sistemas.

"Conhecimento", "experiência", "vivência", "noções", "desejável", "diferencial" ou o nome sem qualificação = Escritório.

### O que não conta

| Situação | Regra |
| --- | --- |
| Canal de contato | WhatsApp, e-mail ou telefone citados só para se candidatar ou falar com a empresa não contam. Contam quando a pessoa vai usá-los no trabalho, como atender clientes por WhatsApp |
| Benefício ou infraestrutura | Notebook ou celular corporativo, internet para home office e auxílios não contam. Ferramenta que a empresa oferece para o trabalho ("CRM próprio para gerir seus clientes") conta como uso de sistema: Escritório |
| Sistema sem nome | Conta como Escritório quando o texto cita um meio digital: sistema, software, aplicativo, portal, plataforma, planilha. Atividade sem meio digital citado ("registrar atividades", "lançar notas", "controlar ordens de serviço", "elaborar relatórios") não conta |
| Equipamento eletrônico | Operar equipamento de medição ou diagnóstico (scanner automotivo, medidor de fibra, balança, leitor) não conta. Rastreadores e telemetria seguem a regra dos sistemas: uso na rotina = Escritório; exigido pelo nome = Especializado. Configurar ou programar equipamentos e redes = Especializado |
| Método ou notação sem ferramenta | BPMN, Scrum, indicadores e "análise de dados" sem ferramenta citada não contam por si |

## Pergunta 2: habilidades digitais citadas

Liste as ferramentas e habilidades digitais que o anúncio cita, separadas por ponto e vírgula. Exemplo: `Excel; SAP; e-mail`. Deixe vazio se não houver.

- **Copie os termos como aparecem no anúncio.** Não traduza nem normalize: "sistemas ERP" e "Senior Mega ERP" ficam separados.
- **Inclua as básicas usadas no trabalho:** e-mail, WhatsApp, Teams.
- **Inclua obrigações fiscais eletrônicas citadas pelo nome:** SPED, eSocial, NF-e e as demais da regra 12.
- **Não copie atividades sem meio digital citado:** "controles", "relatórios".
- **Não copie características pessoais.**

## Pergunta 3: a função principal é de TI?

Marque "sim" quando a função principal é desenvolver, manter, dar suporte ou operar sistemas, software, dados, redes ou infraestrutura de tecnologia.

Usar tecnologia, mesmo de forma especializada, não torna a vaga de TI. Uma vaga pode ser "Especializado" na pergunta 1 e não ser de TI.

| É de TI | Não é de TI |
| --- | --- |
| Desenvolvedor | Assistente fiscal que usa ERP |
| Analista de sistemas | Analista financeiro que usa Power BI |
| Técnico de suporte, help desk | Instalador de fibra (instalação física) |
| Analista de dados ou BI, quando a ferramenta de dados é o centro do trabalho | Designer |
| Administrador de redes | Social media |
| Professor de programação | Vendedor de produtos de tecnologia |

## Pergunta 4: área da ocupação

Marque a área do trabalho que a pessoa vai fazer.

| Área | Quem entra |
| --- | --- |
| Saúde e cuidado | Médicos, enfermagem, técnicos de saúde, cuidadores, farmácia |
| Jurídico e social | Advogados, assistentes sociais, psicólogos, auxiliares jurídicos |
| Educação | Professores, instrutores, monitores, auxiliares de educação |
| Ciência, engenharia e tecnologia | Engenheiros, profissionais e técnicos de TI, técnicos de laboratório e de engenharia |
| Negócios, administração e finanças | Administração, finanças, contabilidade, RH, apoio administrativo, gestores |
| Comércio, vendas e marketing | Vendedores, representantes, operadores de telemarketing, marketing |
| Serviços pessoais, alimentação, limpeza e segurança | Cozinha, garçom, limpeza, portaria, vigilância, beleza, hotelaria |
| Indústria, construção, manutenção e transporte | Produção, operadores de máquina, construção, manutenção, motoristas, logística, estoque e almoxarifado |
| Comunicação, cultura e artes | Jornalistas, designers, fotógrafos, produção cultural, comunicação |
| Ocupação não identificável | O anúncio não diz qual é o trabalho: banco de talentos, "diversas vagas", vaga para PCD sem função, texto só sobre a empresa |

Dois critérios:

- **A área segue a função, não o setor da empresa.** Auxiliar de limpeza de hospital é "Serviços pessoais, alimentação, limpeza e segurança", não "Saúde e cuidado".
- **"Ocupação não identificável" é exceção.** Use só quando não há como saber o trabalho. Título vago com tarefas descritas não conta: julgue pelas tarefas.

## Casos de fronteira

Doze regras resolvem as dúvidas mais comuns da pergunta 1. A numeração é a mesma do formulário.

| Nº | Situação | Decisão |
| --- | --- | --- |
| 1 | "Conhecimento em" um sistema com nome, nos requisitos, sem palavra forte | Escritório. Só sobe com palavra forte ou se for a plataforma central |
| 2 | Ferramenta citada como "desejável" ou "diferencial" | Sistema corporativo (ERP, CRM, folha, jurídico, recrutamento) = Escritório. Ferramenta especializada (Power BI, AutoCAD, Photoshop) = Especializado |
| 3 | Aplicativo, atendimento "online", teleconferência | Aplicativo ou canal de comunicação = Letramento. Aplicativo ou sistema em que a pessoa registra ou consulta dados do trabalho = Escritório |
| 4 | Noções de programação ou VBA em função que não é de TI | Como apoio ou diferencial = Especializado. Desenvolvimento só quando programar é requisito ou atividade central |
| 5 | "Tecnologias digitais", "microinformática" ou "informática" genéricas | Escritório. Dar suporte ou manutenção de hardware e software = Especializado |
| 6 | Marketing e redes sociais | Tráfego pago e campanhas de anúncio online = Especializado, mesmo sem plataforma citada. Publicar em redes sociais, site ou marketplace = Escritório. Criar artes ou banners sem ferramenta citada não conta |
| 7 | Professor | Decide a disciplina. Se o nome da disciplina for vago, decide o curso |
| 8 | Anúncio sem descrição própria, só com o texto do site | Sem exigência digital, com observação |
| 9 | Excel | Recursos do próprio Excel (fórmulas, ProcV, tabela dinâmica, macros) = Escritório. VBA, Power Query ou Power Pivot citados pelo nome = Especializado |
| 10 | Palavras fortes | Só estas fazem um sistema com nome subir: essencial, indispensável, imprescindível, obrigatório, domínio, avançado, experiência comprovada |
| 11 | Segurança eletrônica (CFTV, alarmes, controle de acesso) | Instalar, configurar ou dar manutenção = Especializado. Operar ou monitorar = Escritório. Anúncio que só diz que o local tem câmeras não conta |
| 12 | Obrigações fiscais eletrônicas citadas pelo nome | Contam como sistema com nome: copie nas habilidades e aplique as regras 1 e 10. "Obrigações acessórias" ou "rotinas fiscais" sem nome seguem a regra do sistema sem nome |

A regra 12 vale para: SPED, EFD, ECD, ECF, DCTF/DCTFWeb, eSocial, EFD-Reinf, NF-e, NFS-e, CT-e, MDF-e, GIA, DIRF, PGDAS, Sintegra.

### Professor de disciplina digital

Quem ensina uma disciplina digital precisa dominá-la.

- Lecionar programação ou desenvolvimento de sistemas = Desenvolvimento.
- Lecionar ferramenta ou área digital especializada (design gráfico digital, BI, CAD) = Especializado.
- Se a disciplina não for claramente digital, valem só as ferramentas citadas.

## Observação e dúvidas

A observação é opcional e serve para registrar dúvidas de fronteira. Exemplo: "sistema citado sem dizer se é exigido".

- **Escreva a dúvida e a regra que usou.** Isso permite revisar o caso depois sem refazer a leitura.
- **Não discuta um anúncio específico com outro anotador.** A comparação entre anotações independentes é o que mede a qualidade do codebook.
- **Dúvida sobre a regra, não sobre o anúncio.** Ao pedir esclarecimento à coordenação, descreva a situação em termos gerais, sem colar o anúncio.
- **Caso que nenhuma regra cobre:** aplique a regra mais próxima, marque o nível que ela dá e descreva o caso na observação.
