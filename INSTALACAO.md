# 🔧 Guia de Instalação e Deploy

## Passo 1 — Conseguir sua API key gratuita do Groq

1. Acesse https://console.groq.com/keys
2. Faça login (Google/GitHub)
3. Clique em "Create API Key", dê um nome, copie a chave gerada
4. **Guarde em local seguro** — ela só aparece uma vez

> Isso é gratuito e leva menos de 2 minutos. Eu (Claude) não consigo criar essa
> key por você — é uma credencial pessoal.

---

## Passo 2 — Testar no Google Colab (recomendado primeiro)

1. Acesse https://colab.research.google.com
2. Faça upload do arquivo `agente_analise_dados.ipynb` (Arquivo → Fazer upload de notebook)
3. Na barra lateral esquerda, clique no ícone de chave 🔑 (Secrets)
4. Adicione um novo secret: nome `GROQ_API_KEY`, valor = sua key do passo 1
5. Ative o toggle "Notebook access" para esse secret
6. Rode as células em ordem (Ctrl+Enter em cada uma, ou "Executar tudo")
7. Quando pedir upload do CSV, envie o seu (ou baixe o do curso em
   `https://raw.githubusercontent.com/jam-roz/Projeto_LangChain_Analise_de_Dados/refs/heads/main/data/dados_entregas.csv`
   e faça upload dele)

Se algo der erro, copie a mensagem completa — ela é o que eu preciso para ajudar.

---

## Passo 3 — Rodar o app localmente (opcional, antes do deploy)

```bash
# dentro da pasta do projeto
pip install -r requirements.txt

# crie um arquivo .env (não vai para o Git) com:
# GROQ_API_KEY=sua_key_aqui

streamlit run app.py
```

Abrirá automaticamente em `http://localhost:8501`.

---

## Passo 4 — Deploy no Streamlit Cloud

1. Crie um repositório no GitHub e suba os arquivos: `app.py`, `requirements.txt`
   (o `.ipynb` e a pasta `data/` são opcionais aí, só o app precisa ir para produção)
2. Acesse https://share.streamlit.io e conecte sua conta do GitHub
3. Clique em "New app", selecione o repositório e o arquivo `app.py`
4. Antes de publicar, vá em **Advanced settings → Secrets** e cole:
   ```toml
   GROQ_API_KEY = "sua_key_aqui"
   ```
5. Clique em "Deploy"

Pronto — seu app estará público, exatamente como o print que você me mandou.

---

## Limitações conhecidas e decisões de design

- **Modelo padrão:** `openai/gpt-oss-20b` via Groq — é o que a própria Groq
  recomenda hoje para uso geral gratuito. Troque para `openai/gpt-oss-120b` no
  código se quiser respostas de mais qualidade (mas com menos tokens/dia grátis).
- **Anti-alucinação:** toda pergunta com números passa por 2 etapas — o LLM
  escreve código pandas, o código é *executado de verdade*, e só depois um
  segundo prompt (curto, com o valor já calculado) escreve a frase. O LLM nunca
  "inventa" o número final — ele só recebe ordem de repetir o que já foi calculado.
- **Geração de gráficos:** o código do gráfico é gerado pelo LLM e executado com
  `exec()`. Há um filtro básico de palavras proibidas (`import os`, `subprocess`,
  etc.), mas isso **não é uma sandbox de segurança robusta** — adequado para uso
  pessoal/educacional com seus próprios dados, não para expor publicamente a
  desconhecidos sem revisão adicional.
- **Rate limits:** o plano gratuito do Groq tem limite diário de tokens. Se
  aparecer `RateLimitError`, espere o tempo indicado na mensagem de erro.
