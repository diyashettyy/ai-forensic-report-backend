def test_health_ok(client):
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body.get("status") == "ok"
    assert "time" in body
