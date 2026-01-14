import gradio as gr
from src.rag import chain_with_history


def chat_interface(message, history):
    """
    Função para o Gradio. 
    Nota: 'history' é enviado pelo Gradio, mas o LangChain gerencia 
    o histórico internamente via session_id no 'store'.
    """
    config = {"configurable": {"session_id": "usuario_gradio"}}

    # Usamos .stream para um efeito visual melhor na interface
    full_response = ""
    for chunk in chain_with_history.stream(
        {"input": message}, 
        config=config
    ):
        # O create_retrieval_chain retorna um dict. 
        # Verificamos se a chave 'answer' está no chunk.
        if "answer" in chunk:
            full_response += chunk["answer"]
            yield full_response


demo = gr.ChatInterface(
    fn=chat_interface,
    title="Suporte Técnico FXP-2000",
    description="Assistente especializado em Nobreaks FXP. Consulte manuais e tire dúvidas técnicas.",
    examples=["Qual a autonomia?", "O que é o erro E03?"],
    textbox=gr.Textbox(placeholder="Digite sua dúvida aqui...", container=False, scale=7),
)