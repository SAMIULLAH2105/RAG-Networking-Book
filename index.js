// This is a Console based Node.js application to demonstrate Document Indexing using Langchain, Google Gemini Embeddings and Pinecone Vector Database
import * as dotenv from "dotenv";
dotenv.config();
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { Pinecone } from "@pinecone-database/pinecone";
import { PineconeStore } from "@langchain/pinecone";

async function indexDocument() {
  // 1. Load PDF document
  const PDF_PATH = "./book.pdf";
  const pdfLoader = new PDFLoader(PDF_PATH);
  const rawDocs = await pdfLoader.load();
  console.log("PDF loaded successfully");

  // 2. Chunking documents: instead of loop we will do with langchain's utility
  const textSplitter = new RecursiveCharacterTextSplitter({
    // Maximum number of characters per chunk, and no of chars to overlap b/w consecutive chunks.
    chunkSize: 3500,
    chunkOverlap: 400,
  });
  const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
  console.log("Chunking completed successfully");

  // 3. Vector Embedding and Storage would go here
  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: "text-embedding-004",
  });
  console.log("Embeddings model configured successfully");

  // 4. Database Configuration - initialize pinecone client
  // Below automatically picks PINECONE_API_KEY and configures/make object/instance
  const pinecone = new Pinecone();
  const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);
  console.log("Pinecone configured successfully");

  // 5. Langchain - Game changer (chunking,embeddings,database) - We just configured everything above whole execution will be done here
  await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
    pineconeIndex,
    // How many Chunk embeddings we want to process in parallel
    maxConcurrency: 5,
  });

  console.log("Data Stored successfully");
}

indexDocument();
