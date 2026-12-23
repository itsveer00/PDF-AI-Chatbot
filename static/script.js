
const pdfFile = document.getElementById("pdfFile");
const chooseFileBtn = document.getElementById("chooseFileBtn");
const fileName = document.getElementById("fileName");
const uploadStatus = document.getElementById("uploadStatus");

const questionForm = document.getElementById("questionForm");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");

const chatMessages = document.getElementById("chatMessages");
const chatStatus = document.getElementById("chatStatus");

let pdfUploaded = false;

// Open the file picker.
chooseFileBtn.addEventListener("click", () => {
    pdfFile.click();
});

// Upload selected PDF.
pdfFile.addEventListener("change", async () => {
    const file = pdfFile.files[0];

    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".pdf")) {
        uploadStatus.textContent = "Please select a PDF file.";
        return;
    }

    fileName.textContent = file.name;
    uploadStatus.textContent = "Uploading and processing PDF...";

    pdfUploaded = false;
    questionInput.disabled = true;
    askBtn.disabled = true;
    chooseFileBtn.disabled = true;

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch("/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "PDF upload failed.");
        }

        pdfUploaded = true;

        uploadStatus.textContent =
            data.message || "PDF processed successfully!";

        chatStatus.textContent = "PDF ready";
        questionInput.disabled = false;
        askBtn.disabled = false;

        addMessage(
            "PDF uploaded successfully. You can now ask questions!",
            "bot"
        );

    } catch (error) {
        uploadStatus.textContent = error.message;
        chatStatus.textContent = "Upload failed";
    } finally {
        chooseFileBtn.disabled = false;
    }
});

// Submit a question.
questionForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const question = questionInput.value.trim();

    if (!question || !pdfUploaded) return;

    addMessage(question, "user");

    questionInput.value = "";
    questionInput.disabled = true;
    askBtn.disabled = true;

    chatStatus.textContent = "Thinking...";

    try {
        const response = await fetch("/ask", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question: question
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Could not get an answer.");
        }

        addMessage(data.answer, "bot");

    } catch (error) {
        addMessage("Error: " + error.message, "bot");
    } finally {
        questionInput.disabled = !pdfUploaded;
        askBtn.disabled = !pdfUploaded;
        chatStatus.textContent = "PDF ready";
        questionInput.focus();
    }
});

// Display messages in the chat.
function addMessage(text, sender) {
    const welcome = chatMessages.querySelector(".welcome-message");

    if (welcome) {
        welcome.remove();
    }

    const message = document.createElement("div");

    message.className =
        sender === "user"
            ? "message user-message"
            : "message bot-message";

    // textContent prevents HTML in messages from being executed.
    message.textContent = text;

    chatMessages.appendChild(message);

    chatMessages.scrollTop = chatMessages.scrollHeight;
}
