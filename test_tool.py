
import os
from google import genai
from google.genai import types


# 1. Backend Function
def get_order_status(order_id):
    return {
        "order_id": order_id,
        "status": "shipped",
        "message": "Your order has been shipped."
    }


# 2. Connect to Gemini
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)


# 3. Define Tool
test_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_order_status",
            description="Get the status of an order",
            parameters={
                "type": "OBJECT",
                "properties": {
                    "order_id": {
                        "type": "STRING",
                        "description": "The order ID"
                    }
                },
                "required": ["order_id"]
            }
        )
    ]
)


# 4. Customer Message
customer_message = "What is the status of order 12345?"


# 5. Send Request to Gemini
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=customer_message,
    config=types.GenerateContentConfig(
        tools=[test_tool],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode="ANY"
            )
        )
    )
)


# 6. Get Function Call
function_call = response.function_calls[0]


# 7. Execute Backend Function
function_result = get_order_status(**function_call.args)

print("Backend Execution Result:")
print(function_result)


# 8. Prepare Tool Response
function_response_part = types.Part.from_function_response(
    name=function_call.name,
    response={"result": function_result}
)

function_response_content = types.Content(
    role="user",
    parts=[function_response_part]
)


# 9. Send Result Back to Gemini
final_response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=[
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=customer_message)
            ]
        ),
        response.candidates[0].content,
        function_response_content
    ],
    config=types.GenerateContentConfig(
        tools=[test_tool]
    )
)


# 10. Print Final Answer
print("\nFinal Gemini Response:")
print(final_response.text)
