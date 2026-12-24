import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "agentcore.api:create_app",
        factory=True,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )
