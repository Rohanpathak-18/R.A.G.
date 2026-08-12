from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    max_new_tokens=100
)

model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template="""Write an answer for the following question:
{question}

Use the following text:
{text}""",
    input_variables=["question", "text"]
)

parser = StrOutputParser()

url = 'https://www.flipkart.com/apple-macbook-air-m4-24-gb-512-gb-ssd-macos-sequoia-mc7d4hn-a/p/itm2814d44889ee9?pid=COMH9ZWQSAU7H4TG&lid=LSTCOMH9ZWQSAU7H4TGHNJW6M&marketplace=FLIPKART&q=mackbook+air&store=6bo%2Fb5g&srno=s_1_1&otracker=search&otracker1=search&fm=organic&iid=30fb02e4-14f1-4792-a23c-c9a4bf83be9d.COMH9ZWQSAU7H4TG.SEARCH&ppt=hp&ppn=homepage&ssid=yt4apqmls00000001786556340737&qH=df5086f71de8185c&ov_redirect=true'

loader = WebBaseLoader(url)

docs = loader.load()

print("Number of documents:", len(docs))
print(docs[0].page_content[:5000])

chain = prompt | model | parser

print(
    chain.invoke({
        "question": "What is the product we are talking about",
        "text": docs[0].page_content
    })
)