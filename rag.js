import { PDFParse } from "pdf-parse";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MistralAIEmbeddings } from "@langchain/mistralai"
import dotenv from "dotenv"
dotenv.config()
import fs from "fs"

const df = fs.readFileSync("./gen.pdf")
const loader = new PDFParse({
    data: df
})

const docs = await loader.getText()
const embeddings = new MistralAIEmbeddings({
    apiKey: process.env.MISTRAL_API_KEY,
    model:"mistral-embed"
})
const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 500, chunkOverlap: 0 })

const chunks = await splitter.splitText(docs.text)

const texts = await Promise.all(
    chunks.map(async (chunk) => {
    const embedding = await embeddings.embedQuery(chunk)
    return {
        text: chunk,
        embedding
    }
}))

console.log(texts)