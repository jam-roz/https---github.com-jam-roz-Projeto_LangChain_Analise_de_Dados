"""
Rodar localmente:
    streamlit run app.py

Configuração da API key:
    - Localmente: crie um arquivo .env com GROQ_API_KEY=sua_key (não versione esse arquivo)
    - No Streamlit Cloud: cole a key em Settings > Secrets, no formato:
        GROQ_API_KEY = "sua_key"
"""

import io
import os
import re

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool

load_dotenv()  

st.set_page_config(page_title="Assistente de Análise de Dados", page_icon="📊", layout="centered")

# ---------------------------------------------------------------------------
# 1. API key
# ---------------------------------------------------------------------------
# Ordem de busca: 1) variável de ambiente / .env (uso local)  2) st.secrets (Streamlit Cloud)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    try:
        GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", None)
    except Exception:
        GROQ_API_KEY = None

if not GROQ_API_KEY:
    st.error(
        "⚠️ GROQ_API_KEY não encontrada. Configure em Settings > Secrets "
        "(Streamlit Cloud) ou em uma variável de ambiente / arquivo .env (local)."
    )
    st.stop()

MODELO = "openai/gpt-oss-20b"  

llm = ChatGroq(
    model=MODELO,
    temperature=0,
    max_tokens=4096,          # gpt-oss é modelo de raciocínio: parte do limite vai para "pensar",
                                # por isso precisa ser maior que o padrão (1024)
    reasoning_effort="low",   # reduz quanto o modelo "pensa" antes de responder
    groq_api_key=GROQ_API_KEY,
)


def invocar_llm(prompt: str) -> str:
    """Chama o LLM e garante que nunca retornamos uma resposta vazia sem avisar o que aconteceu."""
    resposta = llm.invoke(prompt).content
    if not resposta or not resposta.strip():
        return ("⚠️ O modelo não retornou texto para esta resposta (comum em prompts mais longos "
                "com modelos de raciocínio). Tente novamente — se persistir, aumente `max_tokens` "
                "no código ou troque o `MODELO`.")
    return resposta

# ---------------------------------------------------------------------------
# 2. Funções auxiliares (idênticas ao notebook)
# ---------------------------------------------------------------------------
BUILTINS_SEGUROS = {
    "len": len, "str": str, "round": round, "sum": sum,
    "min": min, "max": max, "abs": abs, "sorted": sorted, "list": list,
}
PALAVRAS_PROIBIDAS = ["import os", "import sys", "subprocess", "open(", "exec(", "eval(", "__", "shutil", "requests"]


def executar_codigo_pandas(codigo: str, df: pd.DataFrame):
    namespace = {"df": df, "pd": pd}
    try:
        return eval(codigo, {"__builtins__": BUILTINS_SEGUROS}, namespace)
    except SyntaxError:
        exec(codigo, {"__builtins__": BUILTINS_SEGUROS}, namespace)
        return namespace.get("resultado", "Código executado, mas não retornou um valor.")


def informacoes_dataframe(df: pd.DataFrame) -> str:
    linhas, colunas_n = df.shape
    tipos = df.dtypes.astype(str).to_dict()
    nulos = df.isnull().sum()
    nulos_dict = {c: int(n) for c, n in nulos.items() if n > 0}
    duplicados = int(df.duplicated().sum())

    resumo_factual = f"""
Linhas: {linhas}
Colunas: {colunas_n}
Nomes e tipos das colunas: {tipos}
Colunas com valores nulos (coluna: quantidade): {nulos_dict if nulos_dict else 'nenhuma'}
Linhas duplicadas: {duplicados}
"""
    prompt = f"""Você é um analista de dados. Abaixo estão FATOS JÁ CALCULADOS sobre um dataframe.

{resumo_factual}

Escreva um relatório curto em português com:
1. Título: ## 📋 Informações Gerais
2. Visão geral (dimensões do dataset)
3. Lista das colunas e seus tipos
4. Observações sobre nulos e duplicados (se houver)
5. 2-3 sugestões de próximos passos de análise

REGRA ABSOLUTA: use SOMENTE os números fornecidos acima. Não calcule, não estime, não arredonde diferente do que foi dado."""
    return invocar_llm(prompt)


def resumo_estatistico(df: pd.DataFrame) -> str:
    stats = df.describe(include="all").fillna("-").to_markdown()
    prompt = f"""Você é um analista de dados. Abaixo está a saída EXATA de `df.describe()`:

{stats}

Com base SOMENTE nesses dados, escreva um relatório em português com:
1. Título: ## 📊 Relatório de Estatísticas Descritivas
2. Visão geral das colunas numéricas
3. Um parágrafo por coluna numérica relevante, citando os valores exatos da tabela
4. Possíveis outliers, com base em mínimo/máximo
5. Recomendações de próximos passos

REGRA ABSOLUTA: cite apenas números que aparecem literalmente na tabela acima. Nunca invente, arredonde diferente ou calcule novos valores."""
    return invocar_llm(prompt)


def responder_pergunta(pergunta: str, df: pd.DataFrame) -> str:
    colunas_info = ", ".join([f"{c} ({t})" for c, t in df.dtypes.astype(str).items()])
    prompt_codigo = f"""Você tem acesso a um dataframe pandas chamado `df` com estas colunas:
{colunas_info}

Escreva APENAS o código Python (uma ou poucas linhas) que calcula a resposta para:
"{pergunta}"

Regras:
- Use somente pandas e python padrão.
- A última linha deve ser uma expressão que retorna o resultado (não use print).
- Não escreva explicações, nem markdown, nem ```python```. Só o código puro."""

    codigo = llm.invoke(prompt_codigo, max_tokens=512).content
    codigo = re.sub(r"```(python)?", "", codigo).strip()

    if not codigo:
        return "⚠️ O modelo não retornou código para esta pergunta. Tente reformular."

    try:
        resultado = executar_codigo_pandas(codigo, df)
    except Exception as e:
        return f"⚠️ Não consegui calcular isso automaticamente (erro: {e}). Tente reformular a pergunta."

    prompt_texto = f"""O usuário perguntou: "{pergunta}"

O valor EXATO já calculado por código Python é: {resultado}

Escreva uma resposta curta e natural em português com esse valor.

REGRA ABSOLUTA: repita o valor acima exatamente como está. NUNCA arredonde diferente, recalcule ou substitua por outro número."""
    resposta_final = invocar_llm(prompt_texto)
    return f"{resposta_final}\n\n*(valor calculado: `{resultado}`)*"


def gerar_grafico(pergunta: str, df: pd.DataFrame):
    colunas_info = ", ".join([f"{c} ({t})" for c, t in df.dtypes.astype(str).items()])
    amostra = df.head(3).to_dict(orient="records")

    prompt = f"""Você é um especialista em visualização de dados com matplotlib/seaborn.

Solicitação do usuário: "{pergunta}"

Colunas disponíveis: {colunas_info}
Amostra de dados: {amostra}

Escreva APENAS código Python que:
1. Usa `plt` (matplotlib.pyplot) e `sns` (seaborn), já importados.
2. Usa `sns.set_theme()`.
3. Usa somente colunas que existem em `df` (já carregado).
4. Cria título e rótulos dos eixos.
5. NÃO chama plt.show().
6. Não usa nenhuma biblioteca além de pandas, matplotlib e seaborn.

Retorne só o código puro, sem explicações nem markdown."""

    codigo = llm.invoke(prompt, max_tokens=1024).content
    codigo = re.sub(r"```(python)?", "", codigo).strip()

    if not codigo:
        return None, "⚠️ O modelo não retornou código para este gráfico. Tente reformular o pedido."

    if any(p in codigo for p in PALAVRAS_PROIBIDAS):
        return None, "⚠️ Código gerado continha instruções não permitidas por segurança. Tente reformular o pedido."

    fig, ax = plt.subplots(figsize=(10, 6))
    namespace = {"df": df, "pd": pd, "plt": plt, "sns": sns}
    try:
        exec(codigo, namespace)
    except Exception as e:
        plt.close(fig)
        return None, f"⚠️ Erro ao gerar o gráfico: {e}"

    return plt.gcf(), codigo


# ---------------------------------------------------------------------------
# 3. Interface Streamlit
# ---------------------------------------------------------------------------
st.title("📊 Assistente de Análise de Dados")
st.caption("Envie um CSV e explore seus dados com linguagem natural.")

arquivo = st.file_uploader("Envie um arquivo CSV", type=["csv"])

if arquivo is not None:
    if "df" not in st.session_state or st.session_state.get("arquivo_nome") != arquivo.name:
        st.session_state.df = pd.read_csv(arquivo)
        st.session_state.arquivo_nome = arquivo.name
        # limpa resultados antigos ao trocar de arquivo
        for chave in ["relatorio_geral", "relatorio_estatisticas", "resposta_pergunta", "grafico_fig", "grafico_codigo"]:
            st.session_state.pop(chave, None)

    df = st.session_state.df
    st.success(f"Arquivo carregado: {df.shape[0]} linhas × {df.shape[1]} colunas")
    st.dataframe(df.head(), use_container_width=True)

    st.divider()
    st.subheader("⚡ Ações rápidas")

    if st.button("📋 Informações gerais", use_container_width=True):
        with st.spinner("Analisando..."):
            st.session_state.relatorio_geral = informacoes_dataframe(df)

    if st.session_state.get("relatorio_geral"):
        st.markdown(st.session_state.relatorio_geral)
        st.download_button(
            "⬇️ Baixar informações gerais (.md)",
            data=st.session_state.relatorio_geral,
            file_name="informacoes_gerais.md",
            mime="text/markdown",
            key="download_info_geral",
        )

    st.write("")  # pequeno espaçamento entre as duas seções empilhadas

    if st.button("📊 Estatísticas descritivas", use_container_width=True):
        with st.spinner("Calculando..."):
            st.session_state.relatorio_estatisticas = resumo_estatistico(df)

    if st.session_state.get("relatorio_estatisticas"):
        st.markdown(st.session_state.relatorio_estatisticas)
        st.download_button(
            "⬇️ Baixar estatísticas descritivas (.md)",
            data=st.session_state.relatorio_estatisticas,
            file_name="estatisticas_descritivas.md",
            mime="text/markdown",
            key="download_estatisticas",
        )

    st.divider()
    st.subheader("💬 Faça uma pergunta sobre os dados")
    pergunta = st.text_input("Ex: 'Qual é a média do tempo de entrega?'", key="pergunta_input")
    if st.button("Responder pergunta"):
        if pergunta:
            with st.spinner("Calculando resposta..."):
                st.session_state.resposta_pergunta = responder_pergunta(pergunta, df)
        else:
            st.warning("Digite uma pergunta primeiro.")

    if st.session_state.get("resposta_pergunta"):
        st.markdown(st.session_state.resposta_pergunta)
        st.download_button(
            "⬇️ Baixar resposta (.md)",
            data=st.session_state.resposta_pergunta,
            file_name="resposta.md",
            mime="text/markdown",
            key="download_resposta",
        )

    st.divider()
    st.subheader("📈 Criar gráfico com base em uma pergunta")
    pedido_grafico = st.text_input("Ex: 'Crie um gráfico da média de tempo de entrega por clima'", key="grafico_input")
    if st.button("Gerar gráfico"):
        if pedido_grafico:
            with st.spinner("Gerando gráfico..."):
                fig, resultado = gerar_grafico(pedido_grafico, df)
                if fig:
                    st.session_state.grafico_fig = fig
                    st.session_state.grafico_codigo = resultado
                else:
                    st.session_state.grafico_fig = None
                    st.error(resultado)
        else:
            st.warning("Digite o que deseja visualizar primeiro.")

    if st.session_state.get("grafico_fig") is not None:
        st.pyplot(st.session_state.grafico_fig)

        buf = io.BytesIO()
        st.session_state.grafico_fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        st.download_button(
            "⬇️ Baixar gráfico (PNG)",
            data=buf,
            file_name="grafico.png",
            mime="image/png",
            key="download_grafico",
        )
else:
    st.info("⬆️ Envie um CSV para começar.")
