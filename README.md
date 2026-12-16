# Resident Evil — Super-resolução ×4

Projeto de graduação: comparação de interpolação bicúbica (Pillow), EDSR-baseline e ESRGAN (RRDBNet), com fine-tuning no domínio dos cenários pré-renderizados. Não é uma recuperação verificável dos detalhes históricos perdidos.

## Protocolo fixado

- 2.004 imagens após a limpeza, 512 × 448 (largura × altura). O ZIP não inclui o dataset; o número foi informado pelo responsável e aparecia nas saídas salvas dos notebooks originais.
- Divisão agrupada por prefixo do cenário, aproximadamente 70/15/15. As variantes são preservadas. A correção de maiúsculas/minúsculas no prefixo (por exemplo R106/r106) pode mudar as contagens e a composição dos splits; a divisão real é registrada em `data/splits/manifest.csv`. O significado semântico dos prefixos não foi confirmado independentemente.
- Pares LR/HR: redução Pillow BICUBIC de 512 × 448 para 128 × 112, seguida de codificação JPEG qualidade 95, conforme implementação existente. Treinamento com imagens completas RGB [0,1], sem patches. EDSR converte internamente para a faixa [0,255] esperada pelos pesos originais.
- 20 épocas completas por rede, batch 1 inicial, sem early stopping. EDSR: L1, seleção pelo maior PSNR médio por imagem. ESRGAN: L1 + perceptual VGG19 (conv5_4 pré-ativação) + adversarial relativística, seleção pelo menor LPIPS AlexNet. O discriminador totalmente convolucional existente é iniciado do zero, pois o checkpoint ESRGAN inclui só o gerador; é uma adaptação do ESRGAN, não uma reprodução exata do discriminador original.
- Pesos incluídos, mantidos intactos em `src/models/pretrained/`: `edsr_baseline_x4-6b446fab.pt` (16 blocos, 64 canais) e `RRDB_ESRGAN_x4.pth` (23 RRDB, 64 canais, crescimento 32). Carregamento estrito. Não há redução de blocos ou congelamento por padrão.
- A época zero avalia o modelo pré-treinado como controle; best é selecionado exclusivamente entre as épocas treinadas 1–20. Latest permite retomar a partir da última época completa, incluindo estados dos otimizadores, discriminador e scalers. O código impede a mistura de splits ou configurações entre execuções.
- Experimento 1: 128 × 112 → 512 × 448; bicúbica, EDSR/ESRGAN pré-treinados e EDSR/ESRGAN ajustados; mesmas imagens de teste e mesmas referências. PSNR, SSIM e LPIPS, tempo de inferência e médias/desvios por método. Métricas RGB em [0,1], sem corte de bordas, saídas limitadas a [0,1]; LPIPS recebe [-1,1].
- Experimento 2: originais em `data/cleaned` (512 × 448) → 2048 × 1792, uma única ampliação ×4, sem usar nenhuma saída do experimento 1. Bicúbica, EDSR e ESRGAN ajustados; PNG. Avaliação visual, sem ground truth na resolução final. A geração começa com todo o conjunto de teste para os três métodos; depois completa as demais imagens. `TEST_ONLY=True` limita ao teste.

## Como executar

### Instalação em outro computador (Windows 10/11 ou Linux x64)

**Não copie `.venv` de outro computador.** Extraia o ZIP em uma pasta local (pode ter espaços). Use Python 3.11 ou 3.12 de 64 bits e driver NVIDIA atualizado; não é necessário instalar o CUDA Toolkit completo para usar as wheels oficiais. Os pesos de SR já vêm no ZIP. Internet e espaço em disco são necessários na primeira instalação e no primeiro download dos pesos auxiliares (VGG19/AlexNet). Reserve espaço também para até 6.012 PNGs finais de 2048 × 1792; a ocupação depende da compressibilidade. Recomenda-se cerca de 80–100 GB livres antes da execução completa.

**Windows, GTX 1650 / RTX 20–40:** instale Python 3.11 x64 (https://www.python.org/downloads/), incluindo o launcher `py`, e o driver NVIDIA (https://www.nvidia.com/Download/index.aspx). Execute `setup_windows.bat` com duplo clique. O script cria `.venv`, instala o par PyTorch 2.10.0 / torchvision 0.25.0 CUDA 12.6, instala dependências, registra o kernel e verifica operações reais na GPU. Se não concluir, leia o erro antes de iniciar o projeto. Depois, execute `abrir_jupyter.bat` ou abra a pasta no VS Code e selecione `.venv\Scripts\python.exe` como interpretador e **Python (Resident Evil SR)** como kernel dos notebooks.

Alternativas, executadas na raiz do projeto no PowerShell ou CMD:

```bat
py -3.11 setup_env.py --backend cu126
.venv\Scripts\python.exe check_environment.py
.venv\Scripts\python.exe check_environment.py --features
.venv\Scripts\python.exe -m jupyterlab
```

O teste `--features` baixa/cacheia e verifica a VGG19 e AlexNet/LPIPS reais antes de consumir a janela de treinamento. Na primeira execução, exige internet. Para Linux x64:

```bash
python3.11 setup_env.py --backend cu126
.venv/bin/python check_environment.py --features
.venv/bin/python -m jupyterlab
```

| Perfil | Quando usar |
|---|---|
| `cu126` (padrão) | GTX 1650 (Turing) e GPUs NVIDIA compatíveis; driver atualizado |
| `cu128` | RTX 50/Blackwell ou outras GPUs compatíveis com esse runtime |
| `cu130` | GPUs compatíveis com CUDA 13 e driver suficientemente recente |
| `cpu` | Testes de código e preparação; não permite treinamento definitivo |

O modelo exato da GPU e o driver determinam o perfil. Confira com `nvidia-smi`; a versão CUDA mostrada é a capacidade do driver, não a versão do toolkit instalada. Não instale uma variante incompatível nem use `pip install torch` sem escolher o índice oficial. O projeto usa os pares publicados em https://pytorch.org/get-started/previous-versions/ (v2.10.0). Para trocar de perfil, feche os kernels e renomeie/apague **somente** `.venv`, recriando-o; não apague `data`, `models` ou `src/models/pretrained`. O instalador não requer ativar PowerShell nem privilégios administrativos. AMD/Intel/macOS não são cobertos pelo instalador CUDA; em plataformas diferentes use ambiente compatível e diagnóstico CPU explícito, sem promessa de treinamento acelerado.

### Diagnóstico rápido

- `CUDA unavailable` / `Torch not compiled with CUDA enabled`: confira `sys.executable` no notebook. Use o kernel local e reinstale pelo instalador com o perfil CUDA adequado. Se `nvidia-smi` falhar, verifique o driver e reinicie após a instalação.
- `no kernel image` / driver too old: confirme arquitetura GPU e atualize o driver; use o perfil adequado ao hardware, não continue em CPU por engano.
- `DLL load failed`: confira Python x64, driver e Microsoft Visual C++ Redistributable x64 (https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).
- OOM: feche aplicações GPU e reinicie o kernel anterior. Execute novamente o benchmark com a mesma configuração. Não reduza resolução/épocas nem congele camadas sem registrar a decisão.
- `check_environment.py` mostra o executável, GPU, runtime CUDA, versões, VRAM, operação convolucional com backward FP32/AMP e carregamento dos dois checkpoints reais. O arquivo `results/environment.json` registra o ambiente de execução. `--cpu` é somente diagnóstico explícito.

### Ordem de execução dos notebooks

1. Copie os JPG originais para `data/raw/` (o dataset não veio no ZIP). Se já tem o dataset no projeto anterior, mantenha uma cópia dele.
2. Execute `00_run_training_pipeline`, `01_dataset_cleaning`, `02_split` e `03_create_hr_lr_pairs`, nessa ordem. Se já tem `data/cleaned` com 2.004 imagens, prefira reutilizá-lo e começar pelo `02`, preservando exatamente os arquivos selecionados. A limpeza agora tem ordem determinística, ignora arquivos já excluídos ao deduplicar e não substitui `cleaned` se a contagem divergir; a seleção de nomes de duplicatas pode diferir da limpeza anterior. Não force a contagem. Execute 02 e 03 novamente: o agrupamento agora é case-insensitive. Não execute o pré-processamento durante o treinamento.
3. Execute **somente os benchmarks** dos notebooks `04_training_edsr` e `04_training_esrgan` antes de iniciar os treinamentos. Por segurança, `RUN_TRAINING=False` inicialmente. Os benchmarks executam passos reais de treinamento em modelos descartáveis, medem pico CUDA, projetam 20 épocas incluindo validação inicial e periódica e salvamento. Nenhum checkpoint definitivo é alterado. Consulte os dois CSV em `results/benchmark_*.csv` e some as projeções, mantendo margem para imprevistos.
4. Se a projeção e memória forem aceitáveis, altere `RUN_BENCHMARK=False`, `RUN_TRAINING=True` e execute o EDSR. Em seguida faça o mesmo no ESRGAN, sequencialmente, liberando o kernel anterior. O padrão usa FP32 para EDSR, AMP para ESRGAN e recomputação de ativações para o RRDB/VGG/discriminador. Se ocorrer OOM, instabilidade ou se a projeção exceder 24h, não inicie os dois treinamentos sem decidir a configuração. `PARTIAL_FINE_TUNING=True` é uma alternativa explícita no ESRGAN (congela conv_first + RRDB_trunk, mantém treinamento adversarial nas demais camadas). Não é selecionada automaticamente. Refaça o benchmark após mudar configurações. Não há promessa de 20+20 épocas em 24h na GTX 1650.
5. Para continuar um treino interrompido, mantenha a mesma configuração, `RUN_TRAINING=True`, `RESUME=True` e `RUN_BENCHMARK=False`. Uma época incompleta é refeita. Para iniciar um novo treino, arquive `models/edsr` ou `models/esrgan` e seus resultados anteriores. O código não sobrescreve uma execução existente sem solicitação de retomada.
6. Após as duas redes concluírem 20 épocas, execute `05_evaluation`. As métricas ficam em `results/experiment_1/`.
7. Execute o benchmark em `06_final_results` para estimar a geração de todas as imagens. Após conferir a projeção, altere `RUN_GENERATION=True` e execute a célula de geração. A inferência tenta imagem completa primeiro e, se houver OOM, seleciona blocos sobrepostos para aquele método. Isso é somente na inferência, não no treinamento. O tamanho de bloco e a sobreposição ficam registrados no protocolo. A recomposição por blocos pode diferir da inferência integral; verifique visualmente emendas. O benchmark inclui leitura, inferência e gravação PNG, mas não garante concluir em 8h. As imagens válidas já geradas podem ser reaproveitadas numa retomada com o mesmo protocolo. O código recusa misturar resultados de pesos/splits distintos. Para mudar o protocolo, arquive `results/experiment_2` primeiro.
8. As comparações de imagens completas e recortes correspondentes são salvas em `plots/experiment_2/`. As dez primeiras imagens de teste são apenas uma seleção inicial reproduzível, não uma amostra representativa confirmada. Para avaliação científica, utilize o conjunto de teste, não o conjunto de treino.

### Alternativa sem Jupyter (opcional)

Após preparar os dados pelos notebooks 00–03, execute comandos separados no terminal, sempre com o Python da `.venv`. Exemplo Windows:

```bat
.venv\Scripts\python.exe run_project.py benchmark-edsr
.venv\Scripts\python.exe run_project.py benchmark-esrgan
```

Só depois de conferir a memória e a soma das projeções:

```bat
.venv\Scripts\python.exe run_project.py train-edsr
.venv\Scripts\python.exe run_project.py train-esrgan
.venv\Scripts\python.exe run_project.py evaluate
.venv\Scripts\python.exe run_project.py benchmark-final
.venv\Scripts\python.exe run_project.py generate-final
.venv\Scripts\python.exe run_project.py plot-final
```

Cada comando roda em processo separado, liberando a GPU ao terminar. Use `--resume` para continuar o mesmo treinamento, `--gpu 1` para selecionar outra GPU, `--precision fp32` ou `--precision amp` para uma configuração explícita e `--test-only` para gerar somente o conjunto de teste. Refaça o benchmark se mudar a configuração; não misture checkpoints/resultados de experimentos diferentes. No Linux substitua o caminho do interpretador por `.venv/bin/python`.

## Saídas

- `data/reports/cleaning_report.txt`, `data/splits/manifest.csv`
- `models/{edsr,esrgan}/best.pth`, `latest.pth`
- `results/training_metrics_{edsr,esrgan}.csv`, `benchmark_{edsr,esrgan}.csv`
- `results/experiment_1/evaluation_per_image.csv`, `evaluation_summary.csv`, `protocol.json`
- `results/experiment_2/{bicubic,edsr_finetuned,esrgan_finetuned}/*.png`, protocolos e `inference_log.csv`
- `results/benchmark_experiment_2.csv`, `plots/`

## Testes e limitações da revisão

Execute `python -m unittest discover -s tests -v` na raiz do projeto. Os testes CPU usam os checkpoints reais, imagens sintéticas e substituições de VGG/LPIPS apenas no smoke test adversarial para não depender de downloads. O código de produção usa os modelos auxiliares reais. Veja `VALIDATION.md`. A auditoria não treinou as redes nem calculou resultados científicos, porque o dataset e a GTX 1650 não estão disponíveis neste ambiente.

## Referências

- Lim et al., EDSR (2017): https://github.com/sanghyun-son/EDSR-PyTorch
- Wang et al., ESRGAN (2018): https://github.com/xinntao/ESRGAN
- Zhang et al., LPIPS (2018): https://github.com/richzhang/PerceptualSimilarity
