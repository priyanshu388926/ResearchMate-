import httpx
import pytest

from support import SignUp

pytestmark = pytest.mark.integration


async def test_session_cookie_is_hidden_from_scripts_and_other_sites(sign_up: SignUp) -> None:
    client = await sign_up("alice")
    assert (await client.get("/auth/me")).json()["display_name"] == "alice"
    login = await client.post(
        "/auth/login",
        json={"email": client.headers["X-Email"].upper(), "password": "correct horse battery"},
    )
    cookie = login.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=strict" in cookie

    token = login.json()["access_token"]
    client.cookies.clear()
    assert (await client.get("/auth/me")).status_code == 401
    bearer = {"Authorization": f"Bearer {token}"}
    assert (await client.get("/auth/me", headers=bearer)).status_code == 200
    forged = {"Authorization": f"Bearer {token[:-4]}AAAA"}
    assert (await client.get("/auth/me", headers=forged)).status_code == 401


async def test_wrong_password_and_unknown_account_look_the_same(sign_up: SignUp) -> None:
    client = await sign_up("bob")

    async def attempt(email: str) -> httpx.Response:
        body = {"email": email, "password": "wrong password"}
        return await client.post("/auth/login", json=body)

    known = await attempt(client.headers["X-Email"])
    unknown = await attempt("nobody@example.com")
    assert known.status_code == unknown.status_code == 401
    assert known.json() == unknown.json()

    for _ in range(9):
        await attempt(client.headers["X-Email"])
    assert (await attempt(client.headers["X-Email"])).status_code == 429


async def test_duplicate_account_is_rejected(sign_up: SignUp) -> None:
    client = await sign_up("carol")
    body = {
        "email": client.headers["X-Email"],
        "password": "another password",
        "display_name": "x",
    }
    assert (await client.post("/auth/register", json=body)).status_code == 409


@pytest.mark.parametrize("path", ["/documents", "/auth/me"])
async def test_signed_out_requests_are_refused(sign_up: SignUp, path: str) -> None:
    client = await sign_up("dave")
    client.cookies.clear()
    assert (await client.get(path)).status_code == 401
