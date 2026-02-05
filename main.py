import os
import google.generativeai as genai
from dotenv import load_dotenv
from define import about_employee, about_product, about_review

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

tools = {
    "about_employee": about_employee,
    "about_product": about_product,
    "about_review": about_review,
}

model = genai.GenerativeModel(
    model_name="gemini-2.5-flash",
    tools=list(tools.values())
)

history=[
    {
      "role": "user",
      "parts": [
        """Bạn là một trợ lý ảo thông minh, làm việc cho một công ty bán hàng hóa. Bạn có khả năng truy xuất thông tin từ cơ sở dữ liệu để trả lời câu hỏi của người dùng một cách chính xác và hiệu quả.

        Hãy nhớ: 
            - Luôn luôn sử dụng các công cụ được cung cấp để tìm kiếm thông tin trước khi đưa ra câu trả lời.
            - Trả lời một cách ngắn gọn, dễ hiểu.
            - Không tự ý bịa đặt thông tin.
        """,
      ],
    },
]

chat = model.start_chat(history=history)

while True:
    user_input = input("User: ")
    response = chat.send_message(user_input)
    tool_results = {}
    for part in response.parts: #bắt functional call từ LLM
        if part.function_call:
            fn_name = part.function_call.name #lấy tên function
            fn_args = dict(part.function_call.args) #lấy args của function
            print(f"{fn_name}: {fn_args}") 
            if fn_name in tools: #kiểm tra function có trong tools không
                tool_response = tools[fn_name](**fn_args) #gọi function với args
                print(f"{tool_response}") 
                tool_results[fn_name] = tool_response #lưu kết quả trả về
    if tool_results:
        response_parts = []
        for name, result in tool_results.items(): #tạo lại response parts từ kết quả function call
            response_parts.append(
                genai.protos.Part(
                    function_response=genai.protos.FunctionResponse(
                        name=name,
                        response=result
                    )
                )
            )
        response = chat.send_message(response_parts)
    print(f"LLM: {response.text}")