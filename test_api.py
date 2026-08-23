"""
Quick manual test script for the RAG Document Q&A API.
Run the server first (see README), then run: py test_api.py <path_to_pdf_or_txt>
"""
import sys
import requests

BASE_URL = "http://localhost:8000"


def main():
    if len(sys.argv) < 2:
        print("Usage: py test_api.py <path_to_pdf_or_txt>")
        sys.exit(1)

    file_path = sys.argv[1]

    print("1. Checking health...")
    r = requests.get(f"{BASE_URL}/health")
    print(r.json())

    print("\n2. Uploading document...")
    with open(file_path, "rb") as f:
        r = requests.post(f"{BASE_URL}/upload", files={"file": f})
    r.raise_for_status()
    upload_result = r.json()
    print(upload_result)
    document_id = upload_result["document_id"]

    print("\n3. Listing documents...")
    r = requests.get(f"{BASE_URL}/documents")
    print(r.json())

    print("\n4. Asking a question...")
    question = input("Enter a question about the document: ") or "What is this document about?"
    r = requests.post(f"{BASE_URL}/ask", json={"question": question, "document_id": document_id})
    r.raise_for_status()
    result = r.json()
    print(f"\nAnswer: {result['answer']}")
    print(f"\nSources used ({len(result['sources'])}):")
    for s in result["sources"]:
        print(f"  - {s['filename']} (chunk {s['chunk_index']}): {s['content_preview'][:100]}...")


if __name__ == "__main__":
    main()
