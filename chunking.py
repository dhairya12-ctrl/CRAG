from langchain_text_splitters import RecursiveCharacterTextSplitter

def splitting_pdf(document):
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )
    chunks=splitter.split_documents(document)

    print("Total Chunks",len(chunks))

    return chunks