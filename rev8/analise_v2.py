# -*- coding: utf-8 -*-
"""
Análises da Fase 2 sobre as saídas do pipeline_v2.py.

  Friedman/Nemenyi (autorank) nos 9 modelos principais, MSE e MAPE
  Ganho % sobre o Naive (M5)
  E3  BDS nos resíduos do ARIMA (há não linearidade remanescente?)
  E4  NNLS normalizado x restrito x bruto (pesos e desempenho)
  E5  correlação dos erros ARIMA/SVR/MLP + ablação
  E7  desempenho em períodos críticos (volume baixo; variação brusca)
  E9  Diebold-Mariano por barragem (proposto x cada modelo)

Uso:  python analise_v2.py --saida saida_v2
Gera: <saida>/analise/analise_v2.xlsx, relatorio_autorank.txt, cd_*.png, tabelas_latex.tex
"""

import os
import io
import argparse
import contextlib

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import bds
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from autorank import autorank, plot_stats, create_report, latex_table

PROPOSTO = 'Proposto (Ensemble ARIMA,SVR,MLP)'
PRINCIPAIS = [PROPOSTO, 'KG-LSTM-adapt.', 'NST-adapt.', 'EKLT-adapt.',
              'MLP', 'SVR', 'ARIMA', 'MovingAvg', 'Naive']
ROTULO = {PROPOSTO: 'Proposto (Ensemble)'}


def mape(y, p):
    y, p = np.asarray(y), np.maximum(np.asarray(p), 0)
    m = y != 0
    return np.mean(np.abs((y[m] - p[m]) / y[m])) * 100


def metricas(y, p):
    p = np.maximum(p, 0)
    e = y - p
    return {'MAE': np.mean(np.abs(e)), 'MSE': np.mean(e ** 2),
            'RMSE': np.sqrt(np.mean(e ** 2)), 'MAPE (%)': mape(y, p), 'N': len(y)}


def diebold_mariano(e1, e2, perda='quadratica', h=1):
    """DM com correção de Harvey-Leybourne-Newbold. d = L(e1) - L(e2).
    Estatística negativa => modelo 1 tem perda menor."""
    L = (lambda e: e ** 2) if perda == 'quadratica' else np.abs
    d = L(e1) - L(e2)
    T = len(d)
    dm = d - d.mean()
    gamma = [np.sum(dm[k:] * dm[:T - k]) / T for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / T
    estat = d.mean() / np.sqrt(var)
    estat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(np.abs(estat), df=T - 1)
    return estat, p


def rodar_autorank(wide, nome, pasta):
    res = autorank(wide, alpha=0.05, verbose=False, order='ascending')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"\n{'=' * 70}\n{nome}\n{'=' * 70}")
        create_report(res)
        print("\n--- LaTeX ---")
        latex_table(res)
    fig, ax = plt.subplots(figsize=(12, 4))
    plot_stats(res, ax=ax)
    plt.tight_layout()
    fig.savefig(os.path.join(pasta, f"cd_{nome.split()[0].lower()}.png"), dpi=200)
    plt.close(fig)
    resumo = res.rankdf.reset_index().rename(columns={'index': 'Modelo'})
    resumo.insert(0, 'Metrica', nome)
    return buf.getvalue(), resumo, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--saida', default='saida_v2')
    args = ap.parse_args()
    pasta = os.path.join(args.saida, 'analise')
    os.makedirs(pasta, exist_ok=True)

    met = pd.read_excel(os.path.join(args.saida, 'metricas_v2.xlsx'), sheet_name='Metricas')
    pesos = pd.read_excel(os.path.join(args.saida, 'metricas_v2.xlsx'), sheet_name='Pesos')
    prev = pd.read_csv(os.path.join(args.saida, 'previsoes_teste.csv'), parse_dates=['Data'])
    prev_vw = pd.read_csv(os.path.join(args.saida, 'previsoes_valpesos.csv'), parse_dates=['Data'])
    resid = pd.read_csv(os.path.join(args.saida, 'residuos_arima_treino.csv'), index_col=0, parse_dates=True)
    principais = [m for m in PRINCIPAIS if m in met['Modelo'].unique()]
    barragens = sorted(met['Barragem'].unique())
    saidas = {}

    # ---------------- Tabelas de desempenho com precisão (M12) ----------------
    mp = met[met['Modelo'].isin(principais)]
    saidas['MSE_x1e12'] = (mp.pivot(index='Modelo', columns='Barragem', values='MSE') / 1e12).loc[principais]
    saidas['MAPE'] = mp.pivot(index='Modelo', columns='Barragem', values='MAPE (%)').loc[principais]
    saidas['MAE'] = mp.pivot(index='Modelo', columns='Barragem', values='MAE').loc[principais]

    vencedores = []
    for col, nome in [('MSE', 'MSE'), ('MAPE (%)', 'MAPE')]:
        piv = mp.pivot(index='Modelo', columns='Barragem', values=col)
        for b in barragens:
            mn = piv[b].min()
            emp = piv.index[np.isclose(piv[b], mn, rtol=1e-9)].tolist()
            vencedores.append({'Metrica': nome, 'Barragem': b, 'Vencedor(es)': ', '.join(emp)})
    saidas['Vencedores'] = pd.DataFrame(vencedores)

    # ---------------- Ganho sobre o Naive (M5) ----------------
    g = []
    for col in ['MSE', 'MAPE (%)']:
        piv = mp.pivot(index='Modelo', columns='Barragem', values=col)
        ganho = (1 - piv.div(piv.loc['Naive'], axis=1)) * 100
        ganho['Media'] = ganho.mean(axis=1)
        ganho.insert(0, 'Metrica', col)
        g.append(ganho.loc[principais])
    saidas['Ganho_sobre_Naive_%'] = pd.concat(g)

    # ---------------- Friedman / Nemenyi ----------------
    relatorio, resumos = [], []
    for col, nome in [('MSE', 'MSE'), ('MAPE (%)', 'MAPE')]:
        wide = mp.pivot(index='Barragem', columns='Modelo', values=col)[principais]
        wide.columns = [ROTULO.get(c, c) for c in wide.columns]
        txt, resumo, _ = rodar_autorank(wide, nome, pasta)
        relatorio.append(txt)
        resumos.append(resumo)
    with open(os.path.join(pasta, 'relatorio_autorank.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(relatorio))
    saidas['Autorank'] = pd.concat(resumos)

    # ---------------- E3: BDS nos resíduos do ARIMA ----------------
    linhas = []
    for b in barragens:
        r = resid[b].dropna().values[60:]   # descarta o início (inicialização do filtro sazonal)
        estat, p = bds(r, max_dim=4)
        linhas.append({'Barragem': b, 'N': len(r),
                       **{f'BDS_m{m}': estat[i] for i, m in enumerate(range(2, 5))},
                       **{f'p_m{m}': p[i] for i, m in enumerate(range(2, 5))},
                       'Rejeita_iid_5%_todas_dim': bool(np.all(p < 0.05))})
    saidas['E3_BDS_residuos_ARIMA'] = pd.DataFrame(linhas)

    # ---------------- E4: variantes de NNLS ----------------
    ens = [m for m in met['Modelo'].unique() if m.startswith('Ens ') or m == PROPOSTO]
    saidas['E4_E5_Ensembles_MSE'] = met[met['Modelo'].isin(ens)].pivot(index='Modelo', columns='Barragem', values='MSE') / 1e12
    saidas['E4_E5_Ensembles_MAPE'] = met[met['Modelo'].isin(ens)].pivot(index='Modelo', columns='Barragem', values='MAPE (%)')
    rel = met[met['Modelo'].isin(ens)].pivot(index='Modelo', columns='Barragem', values='MSE')
    rel = (rel.div(rel.loc[PROPOSTO], axis=1) - 1) * 100
    rel['Media'] = rel.mean(axis=1)
    saidas['E5_Ablacao_MSE_vs_proposto_%'] = rel
    saidas['E4_Pesos'] = pesos

    # ---------------- E5: correlação dos erros ----------------
    linhas = []
    for nome_part, df in [('Val-pesos', prev_vw), ('Teste', prev)]:
        for b in barragens:
            d = df[(df['Barragem'] == b) & df['Modelo'].isin(['ARIMA', 'SVR', 'MLP'])]
            e = d.assign(Erro=d['Real'] - d['Previsto']).pivot(index='Data', columns='Modelo', values='Erro')
            c = e.corr()
            linhas.append({'Particao': nome_part, 'Barragem': b,
                           'rho(ARIMA,SVR)': c.loc['ARIMA', 'SVR'], 'rho(ARIMA,MLP)': c.loc['ARIMA', 'MLP'],
                           'rho(SVR,MLP)': c.loc['SVR', 'MLP']})
    saidas['E5_Correlacao_erros'] = pd.DataFrame(linhas)

    # ---------------- E7: períodos críticos ----------------
    serie = pd.read_csv(os.path.join(args.saida, 'serie_semanal.csv'), index_col=0, parse_dates=True)
    linhas = []
    for b in barragens:
        d = prev[(prev['Barragem'] == b)]
        real = d[d['Modelo'] == 'Naive'].set_index('Data')['Real']
        # Limiares calculados só com o histórico anterior ao teste (causal)
        hist = serie[b].loc[:real.index[0] - pd.Timedelta(days=1)]
        lim_baixo = np.percentile(hist, 20)
        lim_delta = np.percentile(hist.diff().abs().dropna(), 80)
        mask_baixo = real < lim_baixo
        mask_delta = serie[b].diff().abs().loc[real.index] > lim_delta
        for m in principais:
            p = d[d['Modelo'] == m].set_index('Data')['Previsto'].loc[real.index]
            for nome_reg, mask in [('Volume baixo (<P20 pré-teste)', mask_baixo),
                                   ('Variação brusca (|Δ|>P80 pré-teste)', mask_delta),
                                   ('Teste completo', pd.Series(True, index=real.index))]:
                if mask.sum() < 3:
                    continue
                linhas.append({'Barragem': b, 'Regime': nome_reg, 'Modelo': m,
                               **metricas(real[mask].values, p[mask].values)})
    e7 = pd.DataFrame(linhas)
    saidas['E7_Periodos_criticos'] = e7
    saidas['E7_resumo_MAPE'] = e7.pivot_table(index=['Regime', 'Modelo'], values='MAPE (%)', aggfunc='mean').unstack(0)
    saidas['E7_resumo_N'] = e7[e7.Modelo == PROPOSTO].pivot(index='Barragem', columns='Regime', values='N')

    # ---------------- E9: Diebold-Mariano ----------------
    linhas = []
    for b in barragens:
        d = prev[prev['Barragem'] == b]
        e_prop = (d[d.Modelo == PROPOSTO]['Real'].values - np.maximum(d[d.Modelo == PROPOSTO]['Previsto'].values, 0))
        for m in principais:
            if m == PROPOSTO:
                continue
            dm = d[d.Modelo == m]
            e_m = dm['Real'].values - np.maximum(dm['Previsto'].values, 0)
            for perda in ['quadratica', 'absoluta']:
                s, p = diebold_mariano(e_prop, e_m, perda)
                linhas.append({'Barragem': b, 'Comparado_com': m, 'Perda': perda, 'DM': s, 'p_valor': p,
                               'Resultado_5%': ('Proposto melhor' if (p < 0.05 and s < 0) else
                                                'Concorrente melhor' if (p < 0.05 and s > 0) else
                                                'Sem diferença detectada')})
    e9 = pd.DataFrame(linhas)
    saidas['E9_Diebold_Mariano'] = e9
    saidas['E9_resumo'] = e9.groupby(['Perda', 'Comparado_com'])['Resultado_5%'].value_counts().unstack(fill_value=0)

    # ---------------- Tempos (M3) ----------------
    cols_t = [c for c in ['Tempo_Treino_s', 'Tempo_Busca_Grid_s', 'Tempo_Treino_Final_s', 'Tempo_Inferencia_ms',
                          'Tempo_Inferencia_Combinacao_ms', 'Tempo_Lote_Teste_s', 'Configs_Avaliadas'] if c in met]
    saidas['Tempos_media_dp'] = met[met['Modelo'].isin(principais)].groupby('Modelo')[cols_t].agg(['mean', 'std']).loc[principais]

    with pd.ExcelWriter(os.path.join(pasta, 'analise_v2.xlsx'), engine='openpyxl') as w:
        for nome, df in saidas.items():
            df.to_excel(w, sheet_name=nome[:31])
    print('\n'.join(relatorio))
    print(f"\nAnálises salvas em {pasta}")


if __name__ == '__main__':
    main()
