def normalize_tool_result(result):
    """Return a stable success/data/message/error tool result shape."""

    if isinstance(result, list):
        message = (
            f"Found {len(result)} customer order(s)."
            if result
            else "No customer orders were found."
        )
        return {
            "success": True,
            "data": result,
            "message": message,
            "error": None,
        }

    if not isinstance(result, dict):
        raise TypeError("Tool results must be dictionaries or lists.")

    if (
        isinstance(result.get("success"), bool)
        and "data" in result
        and "error" in result
    ):
        return result

    success = result.get("success")
    if not isinstance(success, bool):
        raise ValueError("Tool result must include a boolean success field.")

    message = result.get("message") or ""

    if not success:
        return {
            "success": False,
            "data": None,
            "message": message or "Tool execution failed.",
            "error": message or "Tool execution failed.",
        }

    data = {
        key: value
        for key, value in result.items()
        if key not in ("success", "message")
    }

    return {
        "success": True,
        "data": data,
        "message": message,
        "error": None,
    }
