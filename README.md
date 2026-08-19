# 📊 Agente de Análise de Dados com LangChain

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white" alt="Jupyter Notebook">
  <img src="https://img.shields.io/badge/Streamlit-Cloud-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LangChain-Agents-1C3C3C?style=flat&logo=langchain&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/Groq-LLM_API-F55036?style=flat&logo=groq&logoColor=white" alt="Groq">
  <img src="https://img.shields.io/badge/pandas-Data_Analysis-150458?style=flat&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/matplotlib%20%7C%20seaborn-Visualização-11557C?style=flat" alt="matplotlib e seaborn">
</p>

Agente autônomo que analisa qualquer arquivo CSV: gera relatórios, responde perguntas em linguagem natural e cria gráficos — escolhendo sozinho a ferramenta certa para cada pedido.

> 🎓 Projeto desenvolvido a partir do curso **LangChain: automatizando análise de dados com agentes**, parceria **Alura / Oracle One**.

---

## 🖼️ Sobre este repositório

Este projeto foi **reconstruído do zero** durante o curso, mantendo o mesmo propósito e as mesmas quatro funcionalidades da aplicação original ensinada em aula, mas com uma arquitetura própria — escrita para corrigir problemas encontrados na primeira tentativa de implementação (detalhados mais abaixo) e para rodar de forma mais estável com os modelos gratuitos disponíveis atualmente na Groq.

## ✨ Funcionalidades

| Funcionalidade | O que faz |
|---|---|
| 📋 **Informações gerais** | Dimensões do dataset, tipos de coluna, valores nulos e duplicados, com sugestões de próximos passos |
| 📊 **Estatísticas descritivas** | Relatório com média, desvio padrão, quartis e possíveis outliers de cada coluna numérica |
| 💬 **Perguntas em linguagem natural** | Responde perguntas quantitativas (médias, contagens, correlações, comparações) sobre os dados enviados |
| 📈 **Geração de gráficos** | Cria visualizações (matplotlib/seaborn) a partir de um pedido em português, sem precisar escrever código |
| ⬇️ **Exportação** | Todo relatório, resposta e gráfico gerado pode ser baixado (.md ou .png) |

Funciona com **qualquer CSV** que você enviar — não é fixo ao dataset de logística usado no curso.

---

## 🧠 Como o agente decide o que fazer

Cada uma das quatro funcionalidades acima é implementada como uma **ferramenta (tool)** independente. Um LLM (via *tool calling*) recebe o pedido do usuário em linguagem natural e decide, em uma única chamada, qual ferramenta chamar — sem precisar que o usuário navegue por menus específicos para cada tipo de análise.

```
Pergunta do usuário
        │
        ▼
 LLM (roteador) decide a ferramenta certa
        │
   ┌────┼────────────┬──────────────┐
   ▼    ▼             ▼              ▼
 Info  Estatísticas  Pergunta      Gráfico
 geral  descritivas  quantitativa
```

---

## 🛡️ Estratégias contra alucinação e distorção dos dados

Esse foi o ponto de maior atenção no desenvolvimento. Na primeira versão do projeto (feita acompanhando as aulas), o agente **alucinava números**: o resultado final apresentado ao usuário não batia com o valor real calculado pelo código Python executado internamente. Isso motivou as seguintes decisões de arquitetura:

### 1. Separação entre "calcular" e "escrever"
Para qualquer pergunta que envolva números, o processo é sempre em duas etapas, nunca uma só:

1. **Cálculo determinístico** — o LLM escreve *apenas o código pandas* necessário; esse código é executado de verdade em Python, e o resultado vem exclusivamente dali (nunca da "memória" do modelo).
2. **Narração** — um segundo prompt, curto, recebe o valor já calculado e só tem permissão de transformá-lo em uma frase em português — com instrução explícita de nunca alterar, arredondar diferente ou substituir o número fornecido.

Isso elimina o cenário em que a resposta final do agente diverge do resultado real — que foi exatamente o bug encontrado na primeira tentativa.

### 2. Relatórios sempre ancorados em fatos pré-calculados
Os relatórios de informações gerais e estatísticas descritivas nunca pedem ao LLM para "analisar os dados" livremente. Em vez disso:
- Todas as métricas (dimensões, tipos, nulos, duplicados, `describe()`) são calculadas primeiro com pandas puro.
- O LLM recebe esses números prontos dentro do prompt e é instruído, de forma explícita ("REGRA ABSOLUTA"), a usar *somente* os valores fornecidos — nunca estimar ou recalcular por conta própria.

### 3. Roteador de ferramenta em uma única chamada (em vez de agente multi-etapas)
A implementação original usava um agente ReAct com múltiplas iterações de raciocínio livre, o que se mostrou instável com modelos menores — inclusive contribuindo para a alucinação. Aqui, o roteamento é feito com **tool calling em uma única chamada**: o LLM escolhe a ferramenta, ela é executada diretamente, e o resultado retorna sem reformulações adicionais em cascata.

### 4. Ambiente restrito para execução de código
Todo código gerado pelo LLM (tanto para responder perguntas quanto para gerar gráficos) roda em um namespace controlado, com acesso apenas a `pandas`, `matplotlib`/`seaborn` e um conjunto mínimo de builtins seguros — e uma lista de bloqueio para instruções potencialmente perigosas (`import os`, `subprocess`, `exec`, `eval`, etc.) antes de qualquer execução.

### 5. Ajuste de orçamento de tokens para modelos de raciocínio
O modelo usado (`openai/gpt-oss-20b`, via Groq) é um modelo de raciocínio: parte do limite de tokens é consumida em "pensamento interno" antes da resposta final. Isso causava respostas **vazias** em perguntas mais complexas (como o relatório de estatísticas). A correção foi aumentar o limite de tokens disponível e reduzir o esforço de raciocínio (`reasoning_effort="low"`) especificamente para deixar mais espaço para a resposta em si — com uma verificação de segurança que avisa o usuário caso, ainda assim, a resposta venha vazia, em vez de falhar silenciosamente.

### 6. Determinismo
Todas as chamadas ao LLM usam `temperature=0`, reduzindo a variação entre execuções repetidas da mesma pergunta.

---

## 🏗️ Stack técnica

- **Linguagem:** Python 3.10+
- **Orquestração do agente:** LangChain (`langchain-core`, `langchain-groq`)
- **LLM:** `openai/gpt-oss-20b` via Groq (gratuito, alta velocidade de inferência)
- **Manipulação de dados:** pandas
- **Visualização:** matplotlib, seaborn
- **Interface web:** Streamlit
- **Deploy:** Streamlit Community Cloud

## 📂 Estrutura do projeto

```
├── agente_analise_dados.ipynb   # notebook para explorar e testar a lógica passo a passo
├── app.py                       # aplicação web (Streamlit) para uso e deploy
├── requirements.txt             # dependências do projeto
├── data/
│   └── dados_entregas.csv       # dataset de exemplo usado no curso (logística de entregas)
├── INSTALACAO.md                # passo a passo de configuração, execução e deploy
└── README.md
```

## 🚀 Como rodar

```bash
pip install -r requirements.txt
streamlit run app.py
```

É necessária uma chave de API gratuita da Groq (console.groq.com/keys), configurada como variável de ambiente `GROQ_API_KEY`.

📖 Para o passo a passo completo — API key, teste no Colab, execução local e deploy no Streamlit Cloud — veja **[INSTALACAO.md](./INSTALACAO.md)**.

---

## 🎓 Créditos

Projeto de estudo desenvolvido durante o curso **LangChain: automatizando análise de dados com agentes**, da parceria **Alura + Oracle One**, com arquitetura adaptada e estendida além do conteúdo original das aulas.
