from fastapi.testclient import TestClient
from app import app
def test_retrieval(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY",raising=False)
    c=TestClient(app)
    assert c.post("/documents",json={"id":1,"text":"Paris is the capital of France"}).status_code==200
    r=c.post("/ask",json={"question":"capital France"}).json()
    assert r["sources"][0]["id"]==1
    assert "Paris" in r["answer"]
