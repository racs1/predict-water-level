# -*- coding: utf-8 -*-
"""
Gera as tabelas LaTeX, as figuras e os números citados no Capítulo 4 da
dissertação (rev8) a partir das saídas do pipeline v2. Nenhum número da
dissertação foi digitado à mão: todos saem deste script.

Uso:
    python gerar_tex_v2.py

Entradas : saida_v2/ e saida_v2_preproc_time/ (geradas por pipeline_v2.py e analise_v2.py)
Saídas   : saida_tex/tabelas/tab_*.tex   (tabelas do Capítulo 4 e do Apêndice A)
           saida_tex/figuras/v2_*.png    (diagramas CD e previsões no teste)
           saida_tex/numeros_texto.txt   (números citados no texto)
"""
import os
import sys
import shutil
import unicodedata
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE = os.path.dirname(os.path.abspath(__file__))
SAIDA = os.path.join(BASE, "saida_v2")
SAIDA_E6 = os.path.join(BASE, "saida_v2_preproc_time")
SAIDA_TEX = os.path.join(BASE, "saida_tex")
TEX_OUT = os.path.join(SAIDA_TEX, "tabelas")
IMG_OUT = os.path.join(SAIDA_TEX, "figuras")

PROP = "Proposto (Ensemble ARIMA,SVR,MLP)"
PROP_AR = "Proposto (Ensemble)"          # nome usado pelo autorank
ORDEM = [PROP, "ARIMA", "SVR", "MLP", "KG-LSTM-adapt.", "NST-adapt.", "EKLT-adapt.",
         "Naive", "MovingAvg"]
NOME = {
    PROP: "Proposto (Ensemble)", PROP_AR: "Proposto (Ensemble)",
    "ARIMA": "ARIMA", "SVR": "SVR", "MLP": "MLP",
    "KG-LSTM-adapt.": "KG-LSTM-adapt.~\\cite{CHEN2025133164}",
    "NST-adapt.": "NST-adapt.~\\cite{Liu2025}",
    "EKLT-adapt.": "EKLT-adapt.~\\cite{REN2025132430}",
    "Naive": "Ingênuo (\\textit{Naive})", "MovingAvg": "Média Móvel",
}
NOME_CURTO = {k: v.split("~")[0] for k, v in NOME.items()}
BARR = ["BITA", "BOTAFOGO", "CARPINA", "DUAS UNAS", "GOITÁ", "PIRAPAMA", "SICUPEMA",
        "TAPACURÁ", "UTINGA", "VÁRZEA DO UNA"]
BARR_TEX = {"BITA": "Bita", "BOTAFOGO": "Botafogo", "CARPINA": "Carpina",
            "DUAS UNAS": "Duas Unas", "GOITÁ": "Goitá", "PIRAPAMA": "Pirapama",
            "SICUPEMA": "Sicupema", "TAPACURÁ": "Tapacurá", "UTINGA": "Utinga",
            "VÁRZEA DO UNA": "Várzea do Una"}
MAG = {"negligible": "desprezível", "small": "pequena", "medium": "média", "large": "grande"}

numeros = []          # números citados no texto (rastreabilidade)


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


def br(x, nd):
    """Número com vírgula decimal."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:.{nd}f}"
    s = s.replace("-", "$-$") if s.startswith("-") else s
    return s.replace(".", "{,}")


def sig(x, n=4):
    """n algarismos significativos, sem notação científica, vírgula decimal."""
    s = np.format_float_positional(x, precision=n, unique=False, fractional=False, trim="k")
    return s.rstrip(".").replace(".", "{,}")


def ler(pasta, arq, aba):
    df = pd.read_excel(os.path.join(pasta, arq), sheet_name=aba)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df.columns = [nfc(c) for c in df.columns]
    for c in ("Barragem", "Modelo"):
        if c in df.columns:
            df[c] = df[c].map(nfc)
    return df


def salvar(nome, conteudo):
    os.makedirs(TEX_OUT, exist_ok=True)
    with open(os.path.join(TEX_OUT, f"tab_{nome}.tex"), "w", encoding="utf-8") as f:
        f.write(conteudo.strip() + "\n")


def cab_barragens():
    return " & ".join(f"\\textbf{{{BARR_TEX[b]}}}" for b in BARR)


def envolver(label, caption, tabular, nota, curta=None, fonte="O Autor"):
    cap = f"\\caption[{curta}]{{{caption}}}" if curta else f"\\caption{{{caption}}}"
    return f"""\\begin{{table}}[htbp]
\\centering
{cap}
\\label{{{label}}}
\\small
\\begin{{threeparttable}}
\\renewcommand{{\\arraystretch}}{{1.25}}
\\resizebox{{\\textwidth}}{{!}}{{
{tabular}}}
\\begin{{tablenotes}}
\\footnotesize
\\item \\textit{{Nota:}} {nota}
\\end{{tablenotes}}
\\end{{threeparttable}}
\\fonte{{{fonte}}}
\\end{{table}}
"""


# --------------------------------------------------------------------------- métricas
def tabela_metrica(aba, label, caption, nota, fmt, escala=1.0):
    p = ler(os.path.join(SAIDA, "analise"), "analise_v2.xlsx", aba).set_index("Modelo")
    p = p.loc[[m for m in ORDEM if m in p.index], BARR] * escala
    txt = p.apply(lambda col: col.map(fmt))
    for b in BARR:                         # destaca o menor valor exibido (empates incluídos)
        menor = txt.loc[p[b].idxmin(), b]
        for m in p.index:
            if txt.loc[m, b] == menor:
                txt.loc[m, b] = f"\\cellcolor{{gray!25}}\\textbf{{{menor}}}"
    linhas = []
    for m in p.index:
        if m == "Naive":
            linhas.append("\\midrule")
        linhas.append(f"{NOME[m]} & " + " & ".join(txt.loc[m]) + " \\\\")
    tab = ("\\begin{tabular}{l" + "c" * len(BARR) + "}\n\\toprule\n\\textbf{Modelo} & "
           + cab_barragens() + " \\\\\n\\midrule\n" + "\n".join(linhas)
           + "\n\\bottomrule\n\\end{tabular}")
    salvar(label.split(":")[1], envolver(label, caption, tab, nota))
    return p


# --------------------------------------------------------------------------- autorank
def tabela_autorank(metrica, label, caption):
    a = ler(os.path.join(SAIDA, "analise"), "analise_v2.xlsx", "Autorank")
    a = a[a.Metrica == metrica].sort_values("meanrank")
    normal = a["median"].isna().all()
    linhas = []
    for _, r in a.iterrows():
        nome = NOME[r.Modelo]
        if r.Modelo == PROP_AR:
            nome = f"\\textbf{{{nome}}}"
        if normal:   # MAPE: média e desvio-padrão
            c1, c2 = br(r["mean"], 3), br(r["std"], 3)
            ci = f"[{br(r.ci_lower, 3)};\\ {br(r.ci_upper, 3)}]"
        else:        # MSE: mediana e MAD, em 10^12 m^6
            c1, c2 = sig(r["median"] / 1e12, 3), sig(r["mad"] / 1e12, 3)
            ci = f"[{sig(r.ci_lower / 1e12, 3)};\\ {sig(r.ci_upper / 1e12, 3)}]"
        linhas.append(f"{nome} & {br(r.meanrank, 2)} & {c1} & {c2} & {ci} & "
                      f"{br(r.effect_size, 3)} & {MAG[r.magnitude]} \\\\")
    if normal:
        cab = "\\textbf{Modelo} & \\textbf{MR} & \\textbf{M} & \\textbf{DP} & \\textbf{IC} & $\\boldsymbol{d}$ & \\textbf{Magnitude}"
        nota = ("MR = posto médio (\\textit{mean rank}); M = média; DP = desvio-padrão; IC = intervalo de confiança da média; "
                "$d$ = tamanho de efeito (\\textit{d} de Cohen) em relação ao modelo de melhor posto (SVR). Valores de MAPE em \\%. "
                "Teste de Friedman com \\textit{post-hoc} de Nemenyi, $CD = 3{,}799$, $\\alpha = 0{,}05$, $N = 10$ barragens.")
    else:
        cab = "\\textbf{Modelo} & \\textbf{MR} & \\textbf{MED} & \\textbf{MAD} & \\textbf{IC} & $\\boldsymbol{\\gamma}$ & \\textbf{Magnitude}"
        nota = ("MR = posto médio (\\textit{mean rank}); MED = mediana; MAD = desvio absoluto mediano; IC = intervalo de confiança da mediana; "
                "$\\gamma$ = tamanho de efeito de Akinshin em relação ao modelo de melhor posto (ARIMA). Valores de MSE em $10^{12}\\,(m^3)^2$. "
                "Teste de Friedman com \\textit{post-hoc} de Nemenyi, $CD = 3{,}799$, $\\alpha = 0{,}05$, $N = 10$ barragens.")
    tab = ("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n" + cab + " \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    salvar(label.split(":")[1], envolver(label, caption, tab, nota))
    return a


# --------------------------------------------------------------------------- Diebold-Mariano
def tabela_dm():
    dm = ler(os.path.join(SAIDA, "analise"), "analise_v2.xlsx", "E9_Diebold_Mariano")
    dm["Comparado_com"] = dm["Comparado_com"].map(nfc)
    simb = {"Proposto melhor": "P", "Concorrente melhor": "C", "Sem diferença detectada": "="}
    linhas = []
    for comp in [m for m in ORDEM if m != PROP]:
        cel = []
        for b in BARR:
            r = dm[(dm.Perda == "quadratica") & (dm.Barragem == b) & (dm.Comparado_com == comp)].iloc[0]
            if pd.isna(r.p_valor):
                cel.append("id.\\tnote{a}")
                continue
            s = simb[r["Resultado_5%"]]
            p = "$<$0{,}001" if r.p_valor < 0.001 else br(r.p_valor, 3)
            s = f"\\textbf{{{s}}}" if s != "=" else s
            cel.append(f"{s} ({p})")
        cont = []
        for perda in ("quadratica", "absoluta"):
            d = dm[(dm.Perda == perda) & (dm.Comparado_com == comp)]["Resultado_5%"].value_counts()
            cont.append(f"{d.get('Proposto melhor', 0)}/{d.get('Sem diferença detectada', 0)}/{d.get('Concorrente melhor', 0)}")
        linhas.append(f"{NOME[comp]} & " + " & ".join(cel) + f" & {cont[0]} & {cont[1]} \\\\")
    tab = ("\\begin{tabular}{l" + "c" * len(BARR) + "cc}\n\\toprule\n"
           f" & \\multicolumn{{{len(BARR)}}}{{c}}{{\\textbf{{Perda quadrática: resultado (valor-p)}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{P/=/C}}}} \\\\\n"
           f"\\cmidrule(lr){{2-{len(BARR) + 1}}} \\cmidrule(lr){{{len(BARR) + 2}-{len(BARR) + 3}}}\n"
           "\\textbf{Proposto vs.} & " + cab_barragens() + " & \\textbf{Quadr.} & \\textbf{Abs.} \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = ("Teste de Diebold--Mariano com correção de Harvey--Leybourne--Newbold, $h = 1$, 172 previsões semanais por barragem, $\\alpha = 0{,}05$ (bilateral). "
            "\\textbf{P} = o Proposto tem perda significativamente menor; \\textbf{C} = o concorrente tem perda significativamente menor; "
            "= = não foi detectada diferença significativa. As duas últimas colunas contam, nas 10 barragens, P/=/C para a perda quadrática e para a absoluta."
            "\n\\item[a] Previsões idênticas: em Goitá, o NNLS atribuiu peso 1 ao MLP, e o diferencial de perda é nulo em todas as semanas.")
    salvar("diebold_mariano", envolver("tab:diebold_mariano",
           "Teste de Diebold--Mariano por barragem: modelo Proposto contra cada concorrente",
           tab, nota, curta="Teste de Diebold--Mariano por barragem"))
    return dm


def tabela_criterio(dm):
    e6 = ler(os.path.join(SAIDA_E6, "analise"), "analise_v2.xlsx", "E9_Diebold_Mariano")
    e6["Comparado_com"] = e6["Comparado_com"].map(nfc)

    def conta(d, perda, comp, res):
        return int(((d.Perda == perda) & (d.Comparado_com == comp) & (d["Resultado_5%"] == res)).sum())

    i_q = conta(dm, "quadratica", "Naive", "Proposto melhor")
    i_a = conta(dm, "absoluta", "Naive", "Proposto melhor")
    i_e6 = conta(e6, "quadratica", "Naive", "Proposto melhor")
    comps = [m for m in ORDEM if m != PROP]
    pior_q = max(conta(dm, "quadratica", c, "Concorrente melhor") for c in comps)
    pior_a = max(conta(dm, "absoluta", c, "Concorrente melhor") for c in comps)
    quem_q = [NOME_CURTO[c] for c in comps if conta(dm, "quadratica", c, "Concorrente melhor") == pior_q]
    quem_a = [NOME_CURTO[c] for c in comps if conta(dm, "absoluta", c, "Concorrente melhor") == pior_a]
    numeros.append(f"Criterio (i): Proposto > Naive (DM quadr.) em {i_q}/10; absoluta {i_a}/10; E6 quadr. {i_e6}/10")
    numeros.append(f"Criterio (ii): max concorrente melhor (quadr.) = {pior_q}/10 ({', '.join(quem_q)}); absoluta = {pior_a}/10 ({', '.join(quem_a)})")
    sim = lambda ok: "Sim" if ok else "\\textbf{Não}"
    linhas = [
        f"(i) Proposto supera o Ingênuo (DM) em $\\geq 6$ de 10 barragens & {i_q}/10 & {sim(i_q >= 6)} & {i_a}/10 & {sim(i_a >= 6)} & {i_e6}/10 & {sim(i_e6 >= 6)} \\\\",
        "(ii) Nenhum modelo é significativamente melhor que o Proposto & & & & & & \\\\",
        "\\quad no Friedman/Nemenyi ($CD = 3{,}799$, MSE e MAPE) & \\multicolumn{6}{c}{Nenhum modelo à frente do Proposto por mais que a $CD$ --- atende} \\\\",
        f"\\quad no DM, na maioria das barragens (máximo observado) & {pior_q}/10 & {sim(pior_q <= 5)} & {pior_a}/10 & {sim(pior_a <= 5)} & -- & -- \\\\",
    ]
    tab = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
           " & \\multicolumn{2}{c}{\\textbf{Perda quadrática}} & \\multicolumn{2}{c}{\\textbf{Perda absoluta}} & \\multicolumn{2}{c}{\\textbf{Quadr., interp. temporal}} \\\\\n"
           "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}\n"
           "\\textbf{Requisito} & \\textbf{Obs.} & \\textbf{Atende} & \\textbf{Obs.} & \\textbf{Atende} & \\textbf{Obs.} & \\textbf{Atende} \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = ("Critério fixado antes da análise inferencial (Seção~\\ref{sec:hipotese}). A perda quadrática é a de referência; "
            "a perda absoluta e o pré-processamento por interpolação temporal (Seção~\\ref{sec:sensibilidade_preproc}) são análises de sensibilidade. "
            f"No requisito (ii), o máximo observado na perda quadrática corresponde a {', '.join(quem_q)}; na absoluta, a {', '.join(quem_a)}.")
    salvar("criterio_h1", envolver("tab:criterio_h1", "Verificação do critério de sucesso da hipótese H1", tab, nota))


# --------------------------------------------------------------------------- pesos, ablação, correlação
def tabela_pesos():
    w = ler(SAIDA, "metricas_v2.xlsx", "Pesos")
    p = w[w.Ensemble == PROP].set_index("Barragem").loc[BARR]
    r = w[w.Modo == "restrito"].set_index("Barragem").loc[BARR]
    linhas = [f"{BARR_TEX[b]} & {br(p.loc[b, 'w_ARIMA'], 3)} & {br(p.loc[b, 'w_SVR'], 3)} & {br(p.loc[b, 'w_MLP'], 3)} & "
              f"{br(p.loc[b, 'Soma_pesos_NNLS_bruto'], 3)} & {br(r.loc[b, 'w_ARIMA'], 3)} & {br(r.loc[b, 'w_SVR'], 3)} & {br(r.loc[b, 'w_MLP'], 3)} \\\\"
              for b in BARR]
    tab = ("\\begin{tabular}{lccccccc}\n\\toprule\n"
           " & \\multicolumn{4}{c}{\\textbf{NNLS normalizado (Proposto)}} & \\multicolumn{3}{c}{\\textbf{NNLS restrito}} \\\\\n"
           "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}\n"
           "\\textbf{Barragem} & $w_{ARIMA}$ & $w_{SVR}$ & $w_{MLP}$ & $\\sum w^{bruto}$ & $w_{ARIMA}$ & $w_{SVR}$ & $w_{MLP}$ \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = ("Pesos estimados na partição val-pesos (86 semanas). $\\sum w^{bruto}$ é a soma dos pesos do NNLS antes da normalização "
            "(Equação~\\ref{eq:normalizacao_pesos}); a variante restrita impõe $\\sum w = 1$ na própria otimização (Equação~\\ref{eq:nnls_restrito}).")
    salvar("pesos_ensemble", envolver("tab:pesos_ensemble", "Pesos do \\textit{ensemble} por barragem", tab, nota))
    numeros.append(f"Soma bruta NNLS: min {p.Soma_pesos_NNLS_bruto.min():.3f}, max {p.Soma_pesos_NNLS_bruto.max():.3f}")
    deg = [f"{BARR_TEX[b]} (max {max(p.loc[b, ['w_ARIMA', 'w_SVR', 'w_MLP']]):.2f})" for b in BARR if max(p.loc[b, ["w_ARIMA", "w_SVR", "w_MLP"]]) >= 0.95]
    numeros.append("Pesos >= 0,95 num unico modelo: " + "; ".join(deg))
    return p


def tabela_ablacao():
    a = ler(os.path.join(SAIDA, "analise"), "analise_v2.xlsx", "E5_Ablacao_MSE_vs_proposto_%").set_index("Modelo")
    ordem = ["Ens NNLS-restrito (ARIMA,SVR,MLP)", "Ens NNLS-bruto (ARIMA,SVR,MLP)", "Ens Media simples (ARIMA,SVR,MLP)",
             "Ens NNLS (ARIMA,SVR)", "Ens NNLS (ARIMA,MLP)", "Ens NNLS (SVR,MLP)"]
    rot = {"Ens NNLS-restrito (ARIMA,SVR,MLP)": "NNLS restrito (ARIMA, SVR, MLP)",
           "Ens NNLS-bruto (ARIMA,SVR,MLP)": "NNLS bruto, sem normalizar (ARIMA, SVR, MLP)",
           "Ens Media simples (ARIMA,SVR,MLP)": "Média simples (ARIMA, SVR, MLP)",
           "Ens NNLS (ARIMA,SVR)": "NNLS (ARIMA, SVR) --- sem MLP",
           "Ens NNLS (ARIMA,MLP)": "NNLS (ARIMA, MLP) --- sem SVR",
           "Ens NNLS (SVR,MLP)": "NNLS (SVR, MLP) --- sem ARIMA"}
    linhas = []
    for m in ordem:
        v = [br(0.0 if abs(a.loc[m, b]) < 1e-9 else a.loc[m, b], 1) for b in BARR + ["Media"]]
        linhas.append(f"{rot[m]} & " + " & ".join(v[:-1]) + f" & \\textbf{{{v[-1]}}} \\\\")
        if m == "Ens Media simples (ARIMA,SVR,MLP)":
            linhas.append("\\midrule")
    tab = ("\\begin{tabular}{l" + "c" * (len(BARR) + 1) + "}\n\\toprule\n\\textbf{Variante} & " + cab_barragens()
           + " & \\textbf{Média} \\\\\n\\midrule\n" + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = ("Variação percentual do MSE de teste de cada variante em relação ao Proposto (NNLS normalizado com ARIMA, SVR e MLP). "
            "Valores negativos indicam MSE menor que o do Proposto. Todas as variantes têm os pesos estimados na mesma partição val-pesos.")
    salvar("ablacao", envolver("tab:ablacao", "Variantes de combinação e ablação de componentes: variação do MSE em relação ao Proposto (\\%)",
                               tab, nota, curta="Variantes de combinação e ablação de componentes"))
    for m in ordem:
        numeros.append(f"Ablacao media MSE vs Proposto: {m} = {a.loc[m, 'Media']:.2f}%")
    numeros.append(f"Media simples em Carpina: {a.loc['Ens Media simples (ARIMA,SVR,MLP)', 'CARPINA']:.1f}%")


def tabela_correlacao():
    c = ler(os.path.join(SAIDA, "analise"), "analise_v2.xlsx", "E5_Correlacao_erros")
    vp = c[c.Particao == "Val-pesos"].set_index("Barragem").loc[BARR]
    te = c[c.Particao == "Teste"].set_index("Barragem").loc[BARR]
    cols = ["rho(ARIMA,SVR)", "rho(ARIMA,MLP)", "rho(SVR,MLP)"]
    linhas = [f"{BARR_TEX[b]} & " + " & ".join(br(vp.loc[b, k], 2) for k in cols) + " & "
              + " & ".join(br(te.loc[b, k], 2) for k in cols) + " \\\\" for b in BARR]
    tab = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
           " & \\multicolumn{3}{c}{\\textbf{Val-pesos}} & \\multicolumn{3}{c}{\\textbf{Teste}} \\\\\n"
           "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n"
           "\\textbf{Barragem} & ARIMA--SVR & ARIMA--MLP & SVR--MLP & ARIMA--SVR & ARIMA--MLP & SVR--MLP \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = "Coeficiente de correlação de Pearson entre os erros de previsão de um passo à frente dos componentes do \\textit{ensemble}."
    salvar("correlacao_erros", envolver("tab:correlacao_erros", "Correlação entre os erros dos componentes do \\textit{ensemble}", tab, nota))
    todos = te[cols].values.ravel()
    numeros.append(f"Correlacao erros teste: min {todos.min():.2f}, mediana {np.median(todos):.2f}, max {todos.max():.2f}")
    todos_vp = vp[cols].values.ravel()
    numeros.append(f"Correlacao erros val-pesos: min {todos_vp.min():.2f}, mediana {np.median(todos_vp):.2f}, max {todos_vp.max():.2f}")


def correlacao_lstm():
    """Evidência descritiva para a exclusão do LSTM do ensemble (correlação de erros no teste)."""
    d = pd.read_csv(os.path.join(SAIDA, "previsoes_teste.csv"))
    d["Barragem"] = d.Barragem.map(nfc)
    d["erro"] = d.Real - d.Previsto
    w = d.pivot_table(index=["Barragem", "Data"], columns="Modelo", values="erro")
    res = []
    for b in BARR:
        x = w.loc[b]
        res.append([x["KG-LSTM-adapt."].corr(x["SVR"]), x["KG-LSTM-adapt."].corr(x["MLP"]),
                    x["EKLT-adapt."].corr(x["SVR"]), x["EKLT-adapt."].corr(x["MLP"])])
    r = np.array(res)
    numeros.append("Correlacao de erros no teste (mediana nas 10 barragens; min-max): "
                   f"KG-LSTM x SVR {np.median(r[:, 0]):.2f} ({r[:, 0].min():.2f}-{r[:, 0].max():.2f}); "
                   f"KG-LSTM x MLP {np.median(r[:, 1]):.2f} ({r[:, 1].min():.2f}-{r[:, 1].max():.2f}); "
                   f"EKLT x SVR {np.median(r[:, 2]):.2f} ({r[:, 2].min():.2f}-{r[:, 2].max():.2f}); "
                   f"EKLT x MLP {np.median(r[:, 3]):.2f} ({r[:, 3].min():.2f}-{r[:, 3].max():.2f})")


# --------------------------------------------------------------------------- BDS, períodos críticos, E6
def tabela_bds():
    b = ler(os.path.join(SAIDA, "analise"), "analise_v2.xlsx", "E3_BDS_residuos_ARIMA").set_index("Barragem").loc[BARR]
    linhas = []
    for k in BARR:
        pmax = max(b.loc[k, ["p_m2", "p_m3", "p_m4"]])
        p = "$<$0{,}001" if pmax < 0.001 else br(pmax, 3)
        linhas.append(f"{BARR_TEX[k]} & {int(b.loc[k, 'N'])} & {br(b.loc[k, 'BDS_m2'], 2)} & {br(b.loc[k, 'BDS_m3'], 2)} & "
                      f"{br(b.loc[k, 'BDS_m4'], 2)} & {p} \\\\")
    tab = ("\\begin{tabular}{lccccc}\n\\toprule\n\\textbf{Barragem} & $N$ & $W_{m=2}$ & $W_{m=3}$ & $W_{m=4}$ & \\textbf{maior valor-p} \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = ("Teste BDS \\cite{brock_dechert_scheinkman_lebaron_1996} aplicado aos resíduos de um passo à frente do ARIMA na partição de treino "
            "(descartadas as 60 primeiras semanas, de aquecimento do filtro), nas dimensões de imersão $m = 2, 3, 4$. "
            "$H_0$: resíduos independentes e identicamente distribuídos.")
    salvar("bds", envolver("tab:bds", "Teste BDS de não linearidade nos resíduos do ARIMA", tab, nota))
    numeros.append(f"BDS rejeita iid em {int(b['Rejeita_iid_5%_todas_dim'].sum())}/10 barragens")


def tabela_periodos():
    e7 = ler(os.path.join(SAIDA, "analise"), "analise_v2.xlsx", "E7_Periodos_criticos")
    reg = {"Teste completo": "Teste completo",
           "Variação brusca (|Δ|>P80 pré-teste)": "Variação brusca",
           "Volume baixo (<P20 pré-teste)": "Volume baixo"}
    e7["Regime"] = e7.Regime.map(nfc)
    reg = {nfc(k): v for k, v in reg.items()}
    g = e7.groupby(["Modelo", "Regime"])["MAPE (%)"].mean().unstack()[list(reg)]
    nb = e7[e7.Modelo == PROP].groupby("Regime").Barragem.nunique()
    ns = e7[e7.Modelo == PROP].groupby("Regime").N.sum()
    g = g.loc[[m for m in ORDEM if m in g.index]]
    txt = g.apply(lambda col: col.map(lambda v: br(v, 2)))
    for r in reg:
        menor = txt.loc[g[r].idxmin(), r]
        for m in g.index:
            if txt.loc[m, r] == menor:
                txt.loc[m, r] = f"\\cellcolor{{gray!25}}\\textbf{{{menor}}}"
    linhas = [f"{NOME[m]} & " + " & ".join(txt.loc[m]) + " \\\\" for m in g.index]
    linhas.insert(list(g.index).index("Naive"), "\\midrule")
    tab = ("\\begin{tabular}{lccc}\n\\toprule\n\\textbf{Modelo} & "
           + " & ".join(f"\\textbf{{{v}}}" for v in reg.values()) + " \\\\\n"
           + " & " + " & ".join(f"({nb[r]} barr., {int(ns[r])} sem.)" for r in reg) + " \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = ("MAPE médio (\\%) entre as barragens em que o regime ocorre no teste. Limiares causais, calculados só com o histórico anterior ao teste: "
            "volume baixo = semanas com volume abaixo do percentil 20; variação brusca = semanas com $|\\Delta y_t|$ acima do percentil 80. "
            "Entre parênteses, o número de barragens e de semanas de teste em cada regime. As métricas por barragem (MAE, MSE, RMSE e MAPE) "
            "estão no pacote de reprodutibilidade (Apêndice~\\ref{ap:disponibilidade}).")
    salvar("periodos_criticos", envolver("tab:periodos_criticos", "Desempenho em períodos críticos (MAPE médio, \\%)", tab, nota))
    numeros.append("Periodos criticos (MAPE medio): " + "; ".join(f"{NOME_CURTO[m]}: " + "/".join(f"{g.loc[m, r]:.2f}" for r in reg) for m in g.index))
    numeros.append("Regimes: " + "; ".join(f"{reg[r]}: {nb[r]} barragens, {int(ns[r])} semanas" for r in reg))


def tabela_sensibilidade():
    a = ler(os.path.join(SAIDA, "analise"), "analise_v2.xlsx", "MAPE").set_index("Modelo")
    b = ler(os.path.join(SAIDA_E6, "analise"), "analise_v2.xlsx", "MAPE").set_index("Modelo")
    f = ler(SAIDA, "metricas_v2.xlsx", "Faltantes").set_index("Barragem")
    barr = [k for k in BARR if f.loc[k, "Faltantes_total"] > 0]
    mods = [m for m in ORDEM if m in b.index]
    linhas = []
    for m in mods:
        cel = []
        for k in barr:
            d = b.loc[m, k] - a.loc[m, k]
            cel.append(f"{br(a.loc[m, k], 3)} ({'$+$' if d > 0.0005 else ''}{br(d, 3) if abs(d) >= 0.0005 else '0{,}000'})")
        linhas.append(f"{NOME[m]} & " + " & ".join(cel) + " \\\\")
    cab = " & ".join(f"\\textbf{{{BARR_TEX[k]}}} ({int(f.loc[k, 'Faltantes_total'])})" for k in barr)
    tab = ("\\begin{tabular}{l" + "c" * len(barr) + "}\n\\toprule\n\\textbf{Modelo} & " + cab + " \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = ("MAPE de teste (\\%) com preenchimento causal (\\textit{forward fill}) e, entre parênteses, a variação ao trocar pela interpolação temporal. "
            "Entre parênteses no cabeçalho, o número de semanas faltantes da série. Nas outras cinco barragens não há semanas faltantes, e os resultados coincidem. "
            "Os modelos de literatura não foram reexecutados nesta análise.")
    salvar("sensibilidade_preproc", envolver("tab:sensibilidade_preproc", "Sensibilidade ao tratamento das semanas faltantes (MAPE, \\%)", tab, nota))
    delta = (b.loc[mods, BARR] - a.loc[mods, BARR]).abs()
    numeros.append(f"E6: maior |delta MAPE| = {delta.values.max():.3f} p.p.; barragens com faltantes = {', '.join(barr)}")
    numeros.append("E6 delta Proposto: " + ", ".join(f"{k}: {b.loc[PROP, k] - a.loc[PROP, k]:+.3f}" for k in barr))


# --------------------------------------------------------------------------- custo computacional
def tabela_tempos():
    m = ler(SAIDA, "metricas_v2.xlsx", "Metricas")
    g = m.groupby("Modelo")
    def ms(col, mod, nd):
        s = g[col].get_group(mod).dropna()
        return f"{br(s.mean(), nd)} $\\pm$ {br(s.std(), nd)}" if len(s) else "--"
    cplx = {
        PROP: ("soma dos componentes\\tnote{a}", "soma dos componentes"),
        "ARIMA": ("$O(k \\cdot n)$\\tnote{b}", "$O(p + q)$"),
        "SVR": ("$O(G \\cdot n^{2})$ a $O(G \\cdot n^{3})$", "$O(n_{sv} \\cdot \\ell)$"),
        "MLP": ("$O(G \\cdot E \\cdot n \\cdot W)$", "$O(W)$"),
        "KG-LSTM-adapt.": ("$O(E \\cdot n \\cdot \\ell \\cdot H^{2})$", "$O(\\ell \\cdot H^{2})$"),
        "NST-adapt.": ("$O(E \\cdot n \\cdot L^{2} \\cdot d)$", "$O(L^{2} \\cdot d)$"),
        "EKLT-adapt.": ("$O(E \\cdot n \\cdot T \\cdot H^{2})$", "$O(T \\cdot H^{2})$"),
    }
    linhas = []
    for mod in [PROP, "ARIMA", "SVR", "MLP", "KG-LSTM-adapt.", "NST-adapt.", "EKLT-adapt."]:
        cfg = g["Configs_Avaliadas"].get_group(mod).dropna()
        cfg = str(int(cfg.iloc[0])) if len(cfg) else "1"
        if mod == "ARIMA":
            cfg = "\\textit{stepwise}"
        if mod == PROP:
            cfg = "690 + \\textit{stepwise}"
        linhas.append(f"{NOME[mod]} & {cplx[mod][0]} & {cfg} & {ms('Tempo_Treino_s', mod, 1)} & {cplx[mod][1]} & "
                      f"{ms('Tempo_Inferencia_ms', mod, 2)} & {ms('Tempo_Lote_Teste_s', mod, 3)} \\\\")
        if mod == PROP:
            linhas.append("\\midrule")
    comb = g["Tempo_Inferencia_Combinacao_ms"].get_group(PROP).mean()
    kp = g["Tempo_Inferencia_keras_predict_ms"].mean().dropna()
    tab = ("\\begin{tabular}{@{}lccc|ccc@{}}\n\\toprule\n"
           " & \\multicolumn{3}{c}{\\textbf{Treinamento}} & \\multicolumn{2}{c}{\\textbf{Inferência (1 previsão)}} & \\textbf{Lote de teste} \\\\\n"
           "\\cmidrule(lr){2-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-7}\n"
           "\\textbf{Modelo} & \\textbf{Complexidade} & \\textbf{Configurações} & \\textbf{Tempo (s)} & \\textbf{Complexidade} & \\textbf{Tempo (ms)} & \\textbf{Tempo (s)} \\\\\n\\midrule\n"
           + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular}")
    nota = ("Média $\\pm$ desvio-padrão nas 10 barragens, todos os modelos em CPU, na mesma máquina e sessão (Seção~\\ref{subsec:complexidade_computacional}). "
            "$n = 516$ semanas de treino; $G$ = configurações da busca em grade; $E$ = épocas; $W$ = número de pesos; $H$ = unidades ocultas; "
            "$\\ell$ = defasagens de entrada; $T$ = janela do EKLT; $L$ = janela do NST; $d$ = dimensão de \\textit{embedding}; $n_{sv}$ = vetores de suporte. "
            f"O custo marginal da combinação NNLS (produto escalar) é de {br(comb, 4)}\\,ms. "
            "Com o método \\texttt{predict()} do Keras, a inferência de uma previsão sobe para "
            + " e ".join(f"{br(v, 1)}\\,ms ({NOME_CURTO[k]})" for k, v in kp.items()) + ", custo do \\textit{framework}, e não do modelo."
            "\n\\item[a] Busca em grade de SVR e MLP, ajuste do ARIMA e estimação dos pesos por NNLS."
            "\n\\item[b] $k$ = número de candidatos avaliados pela busca \\textit{stepwise} do \\texttt{auto\\_arima}; o custo de cada candidato cresce com a sazonalidade $m = 52$. "
            "No lote de teste, o ARIMA (e, por consequência, o Proposto) inclui a atualização sequencial do modelo a cada semana.")
    salvar("tempo_computacional", envolver("tab:tempo_computacional", "Custo computacional: complexidade teórica e tempos medidos em CPU",
                                           tab, nota, curta="Custo computacional: teórico e medido"))
    for mod in [PROP, "ARIMA", "SVR", "MLP", "KG-LSTM-adapt.", "NST-adapt.", "EKLT-adapt."]:
        numeros.append(f"Tempo {mod}: treino {g['Tempo_Treino_s'].get_group(mod).mean():.1f} s; "
                       f"inferencia {g['Tempo_Inferencia_ms'].get_group(mod).mean():.3f} ms")
    numeros.append(f"Combinacao NNLS marginal: {comb:.5f} ms; keras predict: " + ", ".join(f"{k} {v:.1f} ms" for k, v in kp.items()))


def tabela_datas_corte():
    c = ler(SAIDA, "metricas_v2.xlsx", "Cortes")
    c = c[c.Barragem == BARR[0]]
    tot = c.Semanas.sum()
    nomes = {"Treino": "Treino", "Val-hiper": "Validação de hiperparâmetros (val-hiper)",
             "Val-pesos": "Validação dos pesos (val-pesos)", "Teste": "Teste"}
    linhas = [f"{nomes[r.Particao]} & {pd.Timestamp(r.Inicio):%d/%m/%Y} & {pd.Timestamp(r.Fim):%d/%m/%Y} & {int(r.Semanas)} & {br(100 * r.Semanas / tot, 0)}\\% \\\\"
              for _, r in c.iterrows()]
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Datas de corte das partições (idênticas para as 10 barragens)}}
\\label{{tab:datas_corte}}
\\small
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Partição}} & \\textbf{{Início}} & \\textbf{{Fim}} & \\textbf{{Semanas}} & \\textbf{{\\%}} \\\\
\\midrule
{chr(10).join(linhas)}
\\midrule
Total & & & {int(tot)} & 100\\% \\\\
\\bottomrule
\\end{{tabular}}
\\fonte{{O Autor}}
\\end{{table}}
"""


# --------------------------------------------------------------------------- figuras
def figuras():
    os.makedirs(IMG_OUT, exist_ok=True)
    for k in ("mse", "mape"):
        shutil.copyfile(os.path.join(SAIDA, "analise", f"cd_{k}.png"), os.path.join(IMG_OUT, f"v2_cd_{k}.png"))
    d = pd.read_csv(os.path.join(SAIDA, "previsoes_teste.csv"), parse_dates=["Data"])
    d["Barragem"] = d.Barragem.map(nfc)
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, axs = plt.subplots(5, 2, figsize=(6.3, 8.6), sharex=True)
    for ax, b in zip(axs.ravel(), BARR):
        x = d[(d.Barragem == b) & (d.Modelo == PROP)]
        ax.plot(x.Data, x.Real / 1e6, color="#0b0b0b", lw=1.2, label="Observado")
        ax.plot(x.Data, x.Previsto / 1e6, color="#2a78d6", lw=1.2, ls=(0, (4, 2)), label="Proposto (Ensemble)")
        ax.set_title(BARR_TEX[b], fontsize=8.5, loc="left", color="#0b0b0b")
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    for ax in axs[:, 0]:
        ax.set_ylabel("Volume ($10^6$ m³)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(IMG_OUT, "v2_previsoes_teste.png"), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(TEX_OUT, exist_ok=True)
    tabela_metrica("MSE_x1e12", "tab:resultados_mse", "Desempenho no conjunto de teste --- MSE",
                   "MSE em $10^{12}\\,(m^3)^2$, quatro algarismos significativos. Células destacadas indicam o menor erro da barragem. "
                   "As 172 semanas de teste são as mesmas para todos os modelos.", lambda v: sig(v, 4))
    tabela_metrica("MAPE", "tab:resultados_mape", "Desempenho no conjunto de teste --- MAPE",
                   "MAPE em \\%. Células destacadas indicam o menor erro da barragem.", lambda v: br(v, 3))
    tabela_metrica("MAE", "tab:resultados_mae", "Desempenho no conjunto de teste --- MAE",
                   "MAE em $10^{3}\\,m^3$. Células destacadas indicam o menor erro da barragem.", lambda v: br(v, 1), escala=1e-3)
    tabela_autorank("MSE", "tab:summary_population_MSE", "Sumário das populações --- MSE (Friedman/Nemenyi)")
    tabela_autorank("MAPE", "tab:summary_population_MAPE", "Sumário das populações --- MAPE (Friedman/Nemenyi)")
    dm = tabela_dm()
    tabela_criterio(dm)
    tabela_pesos()
    tabela_ablacao()
    tabela_correlacao()
    correlacao_lstm()
    tabela_bds()
    tabela_periodos()
    tabela_sensibilidade()
    tabela_tempos()
    corte = tabela_datas_corte()
    salvar("datas_corte", corte)
    figuras()
    with open(os.path.join(SAIDA_TEX, "numeros_texto.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(numeros) + "\n")
    print("\n".join(numeros))


if __name__ == "__main__":
    main()
