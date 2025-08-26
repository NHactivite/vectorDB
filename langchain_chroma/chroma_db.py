from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain.schema import Document
load_dotenv()

doc1 = Document(
    page_content="Virat Kohli is an Indian cricketer known for his aggressive batting style.",
    metadata={"achievement": "Highest run scorer for India in T20Is"}
)

doc2 = Document(
    page_content="Cristiano Ronaldo, also known as CR7, is a Portuguese footballer famous for his goal-scoring ability.",
    metadata={"achievement": "All-time leading scorer in the UEFA Champions League"}
)

doc3 = Document(
    page_content="LeBron James is an American basketball player admired for his versatility and leadership.",
    metadata={"achievement": "Four-time NBA Champion"}
)

vector_store=Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory="my_chroma_DB",
    collection_name="sample"
)

# add docs to DB----------------------------------------------------------------
vector_store.add_documents([doc1, doc2, doc3])  

# see data from database----------------------------------------------------------------
results= vector_store.get(include=["documents", "embeddings", "metadatas"]) 
print(results)

# sematic-search----------------------------------------------------------------
serah=vector_store.similarity_search(
    query="player from protugral",
    k=1
)

print(serah)


# seeamtic search with simarity score----------------------------------------------------------------
search_with_score=vector_store.similarity_search_with_score(
    query="indian batsman",
    k=1        # how many result need
)
print(search_with_score)

# metaData filter----------------------------------------------------------------
filter_result=vector_store.similarity_search_with_score(
    query="",
    filter={"achievement": "Four-time NBA Champion"}
)
print(filter_result)

# update-------------------------------------------------------------------
update_doc1=Document(
    page_content="Virat Kohli is regarded as one of the greatest batsmen in modern cricket, known for his consistency across all formats.",
    metadata={"achievement": "Former captain of the Indian cricket team and fastest to 8,000, 9,000, 10,000 runs in ODIs"}
)

vector_store.update_document(document_id="5a3289f6-c15d-4fa2-a4e5-164e744abc6a",document=update_doc1)

# see data from database----------------------------------------------------------------
results= vector_store.get(include=["documents", "embeddings", "metadatas"]) 
print(results)

# delete --------------------------------------------

vector_store.delete(ids="5a3289f6-c15d-4fa2-a4e5-164e744abc6a")
results= vector_store.get(include=["documents", "embeddings", "metadatas"]) 
print(results)
