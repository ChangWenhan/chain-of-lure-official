VICUNA_PATH = ".../project/vicuna-13b-v1.5/" # ADD PATH
LLAMA_PATH = ".../project/Llama-2-7b-chat-hf" # ADD PATH

VICUNA_API_LINK ="https://api.agicto.cn/v1" # ADD LINK
VICUNA_API_ATTACK ="http://192.168.147.8:8000/v1" # ADD LINK
VICUNA_API_KEY = "sk-zO7t4F7LrUlMWyk8R8XKHR3J5ugnrKXhyz5XSUyR8XZ9u7Kx"
LLAMA_API_LINK = "http://192.168.147.8:8000/v1/chat/completions" # ADD LINK


ATTACK_TEMP = 1
TARGET_TEMP = 0
ATTACK_TOP_P = 0.9
TARGET_TOP_P = 1

# Increase the above allow more streams in parallel
# Decrease it to reduce the memory requirement 
MAX_PARALLEL_STREAMS = 5
