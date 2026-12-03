"""Read-only API for the pipeline graph."""

from fastapi import APIRouter

from tagdrive.pipeline.graph import pipeline_graph

router = APIRouter(prefix="/api/pipeline")


@router.get("")
def get_pipeline() -> dict:
    return pipeline_graph()
