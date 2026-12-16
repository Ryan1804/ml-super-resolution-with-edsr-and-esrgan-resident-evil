# Resident Evil — Super-resolução ×4

Projeto de graduação: comparação de interpolação bicúbica (Pillow), EDSR-baseline e ESRGAN (RRDBNet), com fine-tuning no domínio dos cenários pré-renderizados. Não é uma recuperação verificável dos detalhes históricos perdidos.

## Execução:

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt

run_project.py
