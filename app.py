import gradio as gr
from gradio.themes import Soft, colors, GoogleFont
from dotenv import load_dotenv
from openai.types.responses import ResponseTextDeltaEvent
import os

# Importations pour générer le PDF
import markdown
from xhtml2pdf import pisa

from agents import Runner
from pipeline.coordinator import CoordinatorAgent

load_dotenv(override=True)

# Répertoire pour les exports (Markdown et PDF)
EXPORT_DIR = "exports"
os.makedirs(EXPORT_DIR, exist_ok=True)

# CSS personnalisé pour un design SaaS propre
custom_css = """
.container { max-width: 1200px; margin: auto; padding-top: 20px; }
.header { text-align: center; margin-bottom: 30px; }
.status-box { background-color: #f8fafc; border-radius: 8px; border: 1px solid #e2e8f0; font-family: monospace; }
.footer { text-align: center; color: #64748b; font-size: 0.9em; margin-top: 30px; }
.report-area { padding: 20px; background: white; border-radius: 10px; border: 1px solid #e2e8f0; min-height: 400px; }
"""

async def run(query: str):
    """Fonction principale qui exécute les agents et renvoie le flux en temps réel."""
    coordinator_agent = CoordinatorAgent().get_agent()
    result = Runner.run_streamed(coordinator_agent, input=query)
    response = ""
    status = ""
    
    # Masquer les boutons d'export pendant la génération
    hide_exports = gr.update(visible=False)
    
    async for event in result.stream_events():
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent) and event.data.delta:
            response += event.data.delta
            yield response, status, hide_exports, hide_exports
        elif event.type == "run_item_stream_event":
            item = event.item
            item_type = getattr(item, "type", "")
            if item_type == "tool_call_item":
                tool_name = getattr(item.raw_item, "name", "")
                status += f"⚙️ {tool_name.replace('_', ' ').title()} en cours...\n"
                yield response, status, hide_exports, hide_exports
    
    # Une fois fini, on rend les boutons d'export visibles
    yield response, status, gr.update(visible=True), gr.update(visible=True)

def export_markdown(content):
    """Génère le fichier Markdown."""
    if not content or content.startswith("*Le plan"):
        return None
    file_path = os.path.join(EXPORT_DIR, "plan_formation.md")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    return file_path

def export_pdf(content):
    """Génère le fichier PDF à partir du Markdown."""
    if not content or content.startswith("*Le plan"):
        return None
    
    # 1. Convertir le Markdown en HTML
    html_content = markdown.markdown(content, extensions=['tables', 'fenced_code'])
    
    # 2. Ajouter du CSS pour la mise en page du PDF
    full_html = f"""
    <html>
    <head>
        <style>
            @page {{ size: A4; margin: 2cm; }}
            body {{ font-family: Helvetica, Arial, sans-serif; line-height: 1.6; color: #334155; }}
            h1 {{ color: #0f172a; text-align: center; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }}
            h2, h3 {{ color: #334155; margin-top: 20px; }}
            table {{ border-collapse: collapse; width: 100%; margin-top: 15px; margin-bottom: 15px; }}
            th, td {{ border: 1px solid #cbd5e1; padding: 10px; text-align: left; }}
            th {{ background-color: #f1f5f9; }}
            code {{ background-color: #f1f5f9; padding: 2px 4px; border-radius: 4px; }}
        </style>
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    # 3. Générer le fichier PDF
    file_path = os.path.join(EXPORT_DIR, "plan_formation.pdf")
    with open(file_path, "w+b") as pdf_file:
        pisa_status = pisa.CreatePDF(full_html, dest=pdf_file)
        
    if getattr(pisa_status, "err", True):
        return None
    return file_path

# Définition du thème
theme = Soft(
    primary_hue=colors.lime,
    secondary_hue=colors.slate,
    font=[GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

# Construction de l'interface Gradio
with gr.Blocks(theme=theme, css=custom_css) as ui:
    with gr.Column(elem_classes="container"):
        
        # En-tête
        with gr.Column(elem_classes="header"):
            gr.Markdown("# 🎓 Architecte de Programme de Formation IA")
            gr.Markdown("Transformez une idée en un programme de formation structuré et validé par des agents IA.")

        with gr.Row():
            # Colonne de gauche (Contrôles et Logs)
            with gr.Column(scale=1):
                with gr.Group():
                    query_textbox = gr.Textbox(
                        label="Sujet de la formation",
                        placeholder="ex: Introduction à la cybersécurité pour débutants",
                        lines=3,
                    )
                    run_button = gr.Button("🚀 Générer le programme", variant="primary")
                
                with gr.Accordion("🛠️ Journal des Agents", open=True):
                    logs = gr.Textbox(
                        label=None,
                        placeholder="Le coordinateur attend vos instructions...",
                        lines=12,
                        elem_classes="status-box"
                    )

            # Colonne de droite (Résultats et Exports)
            with gr.Column(scale=2):
                with gr.Column(elem_classes="report-area"):
                    gr.Markdown("### 📄 Plan de Formation")
                    report = gr.Markdown(
                        value="*Le plan de formation apparaîtra ici après la génération.*",
                        label=None
                    )
                
                # Zone des boutons d'exportation (cachés par défaut)
                with gr.Row():
                    export_md_btn = gr.Button("⬇️ Télécharger en Markdown", variant="secondary", visible=False)
                    export_pdf_btn = gr.Button("⬇️ Télécharger en PDF", variant="primary", visible=False)
                
                # Le composant qui permet de télécharger le fichier généré
                file_output = gr.File(label="Fichier prêt", visible=False)

        # Pied de page
        gr.Markdown("Powered by Multi-Agent Coordinator Framework • 2026", elem_classes="footer")

    # ==========================================
    # LOGIQUE DES ÉVÉNEMENTS (ACTIONS UTILISATEUR)
    # ==========================================
    
    input_params = [query_textbox]
    output_params = [report, logs, export_md_btn, export_pdf_btn]

    # Lancement de la génération via le bouton ou la touche Entrée
    run_button.click(fn=run, inputs=input_params, outputs=output_params)
    query_textbox.submit(fn=run, inputs=input_params, outputs=output_params)

    # Événement d'exportation Markdown
    export_md_btn.click(
        fn=export_markdown, 
        inputs=[report], 
        outputs=[file_output]
    ).then(lambda: gr.update(visible=True), None, file_output)

    # Événement d'exportation PDF
    export_pdf_btn.click(
        fn=export_pdf, 
        inputs=[report], 
        outputs=[file_output]
    ).then(lambda: gr.update(visible=True), None, file_output)

if __name__ == "__main__":
    ui.launch(inbrowser=True)