
use axum::{
    extract::{Multipart, State},
    http::StatusCode,
    routing::post,
    Json,
    Router,
};
use lopdf::Document;
use reqwest::blocking::Client;
use serde_json::{json, Value};
use std::{
    fs,
    sync::{Arc, RwLock},
};
use tower_http::services::ServeDir;

// Store each PDF chunk with its page number and embedding.
#[derive(Clone)]
struct DocumentChunk {
    page_number: u32,
    text: String,
    embedding: Vec<f32>,
}

#[derive(Clone)]
struct AppState {
    chunks: Arc<RwLock<Vec<DocumentChunk>>>,
}

#[derive(serde::Deserialize)]
struct AskRequest {
    question: String,
}

	// Get the text embedding from Ollama.
fn generate_embedding(
    client: &Client,
    text: &str,
) -> Result<Vec<f32>, String> {
    let response = client
        .post("http://localhost:11434/api/embed")
        .json(&json!({
            "model": "nomic-embed-text",
            "input": text
        }))
        .send()
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(|e| e.to_string())?;

    let result: Value = response.json().map_err(|e| e.to_string())?;

    let values = result["embeddings"][0]
        .as_array()
        .ok_or("Could not read embedding from Ollama")?;

    let embedding = values
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
        .collect();

    Ok(embedding)
}

// Calculate cosine similarity.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter()
        .zip(b.iter())
        .map(|(x, y)| x * y)
        .sum();

    let mag_a: f32 = a.iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();

    let mag_b: f32 = b.iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();

    if mag_a == 0.0 || mag_b == 0.0 {
        return 0.0;
    }

    dot / (mag_a * mag_b)
}

// Read the uploaded PDF and create embeddings for its text.
fn process_pdf(pdf_bytes: Vec<u8>) -> Result<Vec<DocumentChunk>, String> {
    fs::create_dir_all("documents")
        .map_err(|e| e.to_string())?;

    let pdf_path = "documents/uploaded.pdf";

    fs::write(pdf_path, pdf_bytes)
        .map_err(|e| e.to_string())?;

    let document = Document::load(pdf_path)
        .map_err(|e| e.to_string())?;

    let pages = document.get_pages();

    let mut all_chunks: Vec<(u32, String)> = Vec::new();

    // Split the extracted text into smaller chunks.
    for page_number in pages.keys() {
        let text = document
            .extract_text(&[*page_number])
            .map_err(|e| e.to_string())?;

        if text.trim().is_empty() {
            continue;
        }

        let words: Vec<&str> = text.split_whitespace().collect();

        let chunk_size = 80;
        let overlap = 10;
        let mut start = 0;

        while start < words.len() {
            let end = std::cmp::min(
                start + chunk_size,
                words.len()
            );

            let chunk = words[start..end].join(" ");

            all_chunks.push((*page_number, chunk));

            if end == words.len() {
                break;
            }

            start = end - overlap;
        }
    }

    if all_chunks.is_empty() {
        return Err("No readable text was found in this PDF.".into());
    }

    // Create embeddings for each chunk.
    let client = Client::new();
    let mut embedded_chunks = Vec::new();

    for (page_number, text) in all_chunks {
        let embedding = generate_embedding(&client, &text)?;

        embedded_chunks.push(DocumentChunk {
            page_number,
            text,
            embedding,
        });
    }

    Ok(embedded_chunks)
}

// Find relevant PDF content and generate the answer.
fn answer_question(
    chunks: Vec<DocumentChunk>,
    question: String,
) -> Result<String, String> {
    if chunks.is_empty() {
        return Err("Please upload a PDF first.".into());
    }

    let client = Client::new();

    let question_embedding =
        generate_embedding(&client, &question)?;

    let mut results: Vec<(f32, usize)> = chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| {
            (
                cosine_similarity(
                    &question_embedding,
                    &chunk.embedding
                ),
                index
            )
        })
        .collect();

    results.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Initial relevance cutoff. We will calibrate this later.
    if results.first().map(|r| r.0).unwrap_or(0.0) < 0.50 {
        return Ok(
            "The provided PDF does not contain enough information to answer this question."
                .into()
        );
    }

    let mut context = String::new();

    for (_score, index) in results.iter().take(3) {
        let chunk = &chunks[*index];

        context.push_str(&format!(
            "[PDF Page {}]\n{}\n\n",
            chunk.page_number,
            chunk.text
        ));
    }

    let system_prompt = "
You are a PDF question-answering assistant.

IMPORTANT RULES:
1. Answer using ONLY the supplied PDF excerpts.
2. Do not use your general knowledge.
3. Do not invent or assume information.
4. If the excerpts do not contain enough information,
   say: The provided PDF does not contain enough
   information to answer this question.
5. Mention the PDF page number supporting your answer.
6. Keep the answer clear and concise.
";

    let user_prompt = format!(
        "PDF EXCERPTS:\n{}\n\nUSER QUESTION:\n{}",
        context,
        question
    );

    let response = client
        .post("http://localhost:11434/api/chat")
        .json(&json!({
            "model": "qwen2.5:3b",
            "stream": false,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ]
        }))
        .send()
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(|e| e.to_string())?;

    let result: Value =
        response.json().map_err(|e| e.to_string())?;

    let answer = result["message"]["content"]
        .as_str()
        .unwrap_or("Could not generate an answer.");

    Ok(answer.to_string())
}

// Handle PDF upload requests.
async fn upload_pdf(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> (StatusCode, Json<Value>) {
    let mut pdf_bytes = None;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"message": e.to_string()}))
                );
            }
        };

        if field.name() == Some("file") {
            match field.bytes().await {
                Ok(bytes) => {
                    pdf_bytes = Some(bytes.to_vec());
                    break;
                }
                Err(e) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"message": e.to_string()}))
                    );
                }
            }
        }
    }

    let Some(bytes) = pdf_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"message": "No PDF file was provided."}))
        );
    };

    // Basic file validation.
    if bytes.len() > 20 * 1024 * 1024 {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({"message": "PDF must be 20 MB or smaller."}))
        );
    }

    if !bytes.starts_with(b"%PDF-") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"message": "The uploaded file is not a valid PDF."}))
        );
    }

    // PDF extraction and embeddings are blocking operations.
    let processing = tokio::task::spawn_blocking(move || {
        process_pdf(bytes)
    }).await;

    let chunks = match processing {
        Ok(Ok(chunks)) => chunks,
        Ok(Err(error)) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"message": error}))
            );
        }
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"message": error.to_string()}))
            );
        }
    };

    let count = chunks.len();

    match state.chunks.write() {
        Ok(mut stored_chunks) => {
            *stored_chunks = chunks;
        }
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"message": "Could not store PDF data."}))
            );
        }
    }

    (
        StatusCode::OK,
        Json(json!({
            "message": format!(
                "PDF uploaded successfully! {} text chunks processed.",
                count
            )
        }))
    )
}

// Browser endpoint: ask a question.
async fn ask_question(
    State(state): State<AppState>,
    Json(request): Json<AskRequest>,
) -> (StatusCode, Json<Value>) {
    if request.question.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"answer": "Please enter a question."}))
        );
    }

    let chunks = match state.chunks.read() {
        Ok(stored_chunks) => stored_chunks.clone(),
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"answer": "Could not access PDF data."}))
            );
        }
    };

    let question = request.question;

    let processing = tokio::task::spawn_blocking(move || {
        answer_question(chunks, question)
    }).await;

    match processing {
        Ok(Ok(answer)) => (
            StatusCode::OK,
            Json(json!({"answer": answer}))
        ),
        Ok(Err(error)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"answer": error}))
        ),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"answer": error.to_string()}))
        ),
    }
}

#[tokio::main]
async fn main() {
    let state = AppState {
        chunks: Arc::new(RwLock::new(Vec::new())),
    };

    let app = Router::new()
        .route("/upload", post(upload_pdf))
        .route("/ask", post(ask_question))
        .fallback_service(ServeDir::new("static"))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(
        "127.0.0.1:3000"
    )
    .await
    .expect("Could not start server");

    println!("PDF chatbot running at http://127.0.0.1:3000");

    axum::serve(listener, app)
        .await
        .expect("Server error");
}
