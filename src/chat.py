from rag_pipeline import build_qa_chain

def main():
    qa = build_qa_chain()

    print("RAG Chat Ready! Type 'exit' to quit.\n")

    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break

        result = qa.invoke({"query": query})

        print("\nAnswer:\n", result["result"])
        print("\n--- Sources ---")
        for doc in result["source_documents"]:
            print(doc.metadata.get("source"))
        print()

if __name__ == "__main__":
    main()
