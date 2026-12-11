const BASE_URL = "http://127.0.0.1:8000";

async function testBackend() {
    const response = await fetch(`${BASE_URL}/`);
    const data = await response.json();

    const outputBox = document.getElementById("output");
    outputBox.textContent = data.message;
}