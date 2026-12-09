import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

PDF_PATH = "hr_policy.pdf"


def main():
    reader = PdfReader(PDF_PATH)
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)

    ids, docs, metas = [], [], []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for j, chunk in enumerate(splitter.split_text(text)):
            ids.append(f"p{page_num}_c{j}")
            docs.append(chunk)
            metas.append({"page": page_num, "source": PDF_PATH})

    client = chromadb.PersistentClient(path="chroma_db")
    try:
        client.delete_collection("manual")
    except Exception:
        pass
    collection = client.create_collection(
        "manual", embedding_function=embedding_functions.DefaultEmbeddingFunction()
    )
    collection.add(ids=ids, documents=docs, metadatas=metas)
    print(f"Loaded {len(reader.pages)} pages, stored {len(docs)} chunks")


if __name__ == "__main__":
    main()