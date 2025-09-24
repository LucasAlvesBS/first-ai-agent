from langchain_chroma.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.prompts import ChatPromptTemplate

CAMINHO_DB = "db"

prompt_template = """
Você é um assistente que responde detalhadamente a pergunta do usuário.
Pergunta: {pergunta}

Informações disponíveis abaixo:
{base_conhecimento}

Instruções:
1. Responda diretamente a pergunta do usuário.
2. Responda no idioma português do Brasil.

Responda de forma clara e objetiva.
"""

def perguntar():
    pergunta = input('Escreva a sua pergunta: ')

    # carregar o banco de dados
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=embeddings)

    # comparar a pergunta do usuário (embedding) com o banco de dados
    resultados = db.similarity_search_with_relevance_scores(pergunta, k=10)

    if len(resultados) == 0 or resultados[0][1] < 0.5:
        print('Não conseguiu encontrar alguma informação relevante na base de dados.')
        return

    textos_resultados = []
    for resultado in resultados:
        texto = resultado[0].page_content
        textos_resultados.append(texto)

    base_conhecimento = "\n\n----\n\n".join(textos_resultados)
    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt = prompt.invoke({ "pergunta": pergunta, "base_conhecimento": base_conhecimento })

    modelo = ChatOllama(model="llama3", temperature=0)
    texto_resposta = modelo.invoke(prompt).content
    print("Resposta da IA:", texto_resposta)

perguntar()


