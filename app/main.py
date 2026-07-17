import json
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, APIRouter, HTTPException, BackgroundTasks, status, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.schemas import (
    ChatStreamRequest,
    SummarizeRequest,
    EmbeddingRequest,
    IngestRequest,
    ChatWithToolsRequest,
    IngestImagesRequest,
    SearchRequest,
    ExtractRequest,
    WebSearchRequest,
)
from app.services.llm_service import chat_stream, summarize_text, get_embedding, chat_with_tools
from app.services.vector_service import (
    init_qdrant_collection,
    store_document_vectors,
    store_image_vectors,
    search_relevant_chunks,
    delete_document_vectors,
)
from app.services.document_service import extract_text
from app.services.search_service import unified_web_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize vector collection at startup
    try:
        await init_qdrant_collection()
    except Exception as e:
        logger.error("Failed to initialize Qdrant collection: %s", e)
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="CixioHub Standalone AI/ML Microservice",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter(prefix="/api/v1")


@router.post("/chat/stream")
async def handle_chat_stream(payload: ChatStreamRequest):
    async def event_generator():
        in_thinking = False
        try:
            async for token in chat_stream(payload.messages, think=payload.think):
                if token == "<think>":
                    in_thinking = True
                    continue
                elif token == "</think>":
                    in_thinking = False
                    continue

                if in_thinking:
                    data = {"thinking": token}
                else:
                    data = {"delta": token}
                yield f"data: {json.dumps(data)}\n\n"
        except Exception as exc:
            logger.error("Error generating stream: %s", exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/chat/summarize")
async def handle_summarize(payload: SummarizeRequest):
    try:
        summary = await summarize_text(payload.text)
        return {"summary": summary}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


@router.post("/embeddings")
async def handle_embeddings(payload: EmbeddingRequest):
    try:
        embedding = await get_embedding(payload.text)
        return {"embedding": embedding}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


@router.post("/documents/ingest")
async def handle_ingest(payload: IngestRequest):
    try:
        chunks_stored = await store_document_vectors(
            user_id=payload.user_id,
            document_id=payload.document_id,
            text=payload.text,
            filename=payload.filename,
            session_id=payload.session_id,
        )
        return {"chunks_stored": chunks_stored}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


@router.post("/chat/tools")
async def handle_chat_with_tools(payload: ChatWithToolsRequest):
    try:
        message = await chat_with_tools(
            messages=payload.messages,
            tools=payload.tools,
            think=payload.think,
        )
        return {"message": message}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


@router.post("/documents/ingest_images")
async def handle_ingest_images(payload: IngestImagesRequest):
    try:
        chunks_stored = await store_image_vectors(
            user_id=payload.user_id,
            document_id=payload.document_id,
            filename=payload.filename,
            image_metadata=payload.image_metadata,
            session_id=payload.session_id,
        )
        return {"chunks_stored": chunks_stored}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


@router.post("/documents/search")
async def handle_search(payload: SearchRequest):
    try:
        results = await search_relevant_chunks(
            user_id=payload.user_id,
            query=payload.query,
            limit=payload.limit,
            retrieval_mode=payload.retrieval_mode,
            use_hyde=payload.use_hyde,
            allowed_document_ids=payload.allowed_document_ids,
            session_id=payload.session_id,
            selected_document_ids=payload.selected_document_ids,
            use_reranker=payload.use_reranker,
            include_meta=payload.include_meta,
        )
        return {"results": results}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def handle_delete_document(document_id: str, user_id: str = Query(...)):
    try:
        import uuid
        await delete_document_vectors(
            user_id=uuid.UUID(user_id),
            document_id=uuid.UUID(document_id),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


@router.post("/extract")
async def handle_extract(payload: ExtractRequest):
    try:
        text = await extract_text(
            file_path=payload.file_path,
            file_type=payload.file_type,
        )
        return {"text": text}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


@app.get("/")
async def root():
    return {"status": "ok", "service": settings.app_name}


@app.get("/health")
async def health():
    return {"status": "ok"}


@router.post("/web/search")
async def handle_web_search(payload: WebSearchRequest):
    try:
        result = await unified_web_search(payload.query, max_results=payload.max_results)
        return {"result": result}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc)
        )


app.include_router(router)
