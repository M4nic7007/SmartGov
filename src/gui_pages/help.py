# src/gui_pages/help.py
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .base import BasePage


HELP_TEXT = (
    "Manual de Utilização — SmartGov (GUI)\n"
    "1) Página Dashboard\n"
    "   Contém a visualização principal do sistema em tempo real.\n"
    "\n"
    "   Botões:\n"
    "   - Iniciar: ativa o motor e inicia a leitura das câmaras.\n"
    "   - Parar: pára o motor, liberta as câmaras e interrompe a escrita no InfluxDB.\n"
    "   - Mostrar vídeo: liga/desliga a visualização dos frames (reduz uso de CPU).\n"
    "\n"
    "   Indicadores:\n"
    "   - Estado: ATIVA/INATIVA indica se o motor está a processar.\n"
    "   - Influx: ON/OFF indica se a telemetria está ativa.\n"
    "   - Cams: indica se as câmaras de Face, Postura e Mãos estão ativas.\n"
    "   - Os estados apresentados (OK / RISCO / MÁ) resultam de avaliação temporal.\n"
    "\n"
    "2) Página Configurações\n"
    "   Permite configurar os principais parâmetros do sistema:\n"
    "   - Índices das câmaras (Face / Postura / Mãos)\n"
    "   - Caminhos dos modelos treinados (outputs/*.pkl)\n"
    "   - Parâmetros do InfluxDB (URL / ORG / BUCKET / TOKEN)\n"
    "\n"
    "   Recomendações:\n"
    "   - Confirmar os índices das câmaras no Windows (Gestor de Dispositivos).\n"
    "   - Garantir que os ficheiros .pkl existem nos caminhos indicados.\n"
    "   - Alterações entram em vigor após reiniciar a aplicação.\n"
    "\n"
    "3) Página Telemetria\n"
    "   Apresenta informação de estado e diagnóstico do sistema:\n"
    "   - Estado do motor e do InfluxDB\n"
    "   - Contadores de pontos escritos por sessão\n"
    "   - Últimos valores classificados (Face, Postura, Mãos)\n"
    "   - Tempo desde a última escrita\n"
    "\n"
    "   Botões:\n"
    "   - Abrir Influx: abre a interface web do InfluxDB no browser\n"
    "\n"
    "4) Resolução de Problemas\n"
    "   A) Não aparece vídeo\n"
    "      - Confirmar mensagens no terminal ([OK] Câmara ... aberta.)\n"
    "      - Confirmar se não foi iniciado em modo --no-cam\n"
    "      - Confirmar índices corretos das câmaras (Face/Postura/Mãos)\n"
    "\n"
    "   B) Influx OFF / erros\n"
    "      - Confirmar se o InfluxDB está a correr\n"
    "      - Confirmar token, organização e permissões\n"
    "      - Garantir que não existem duas instâncias do InfluxDB ativas\n"
    "\n"
    "   C) Consumo elevado de CPU\n"
    "      - Desligar 'Mostrar vídeo'\n"
    "      - Reduzir --fps (ex: 3) e/ou --gui-fps (ex: 15)\n"
    "\n"
    "5) Dicas finais\n"
    "   - O sistema continua a classificar mesmo com o vídeo desligado.\n"
    "   - O botão 'Parar' deve ser usado antes de fechar a aplicação.\n"
    "   - A execução via ficheiro .bat é o método recomendado.\n"
)



class HelpPage(BasePage):
    def __init__(self, master):
        super().__init__(master, style="Main.TFrame", padding=(12, 12))

        # Área com scrollbar
        frame = ttk.Frame(self, style="Main.TFrame")
        frame.pack(fill="both", expand=True)

        scroll = ttk.Scrollbar(frame, orient="vertical")
        scroll.pack(side="right", fill="y")

        self.txt = tk.Text(
            frame,
            wrap="word",
            yscrollcommand=scroll.set,
            height=24,
            bd=0,
            highlightthickness=0,
        )
        self.txt.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.txt.yview)

        # Conteúdo + read-only
        self.txt.insert("1.0", HELP_TEXT)
        self.txt.config(state="disabled")
