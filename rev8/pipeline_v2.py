# -*- coding: utf-8 -*-
"""
Pipeline v2 — revisão pós-banca (rev8).

Reaproveita as classes de `pipeline_rev7.py` (cópia intocada do pipeline final da rev7)
e corrige os pontos levantados na banca e no diagnóstico do código:

  D1  pré-processamento causal (ffill) + relatório de semanas faltantes
  D2  NNLS normalizado a posteriori (rev7) x NNLS restrito (soma 1) — ambos registrados
  D3  validação dividida: val-hiper (escolhe hiperparâmetros) e val-pesos (ajusta o NNLS)
  D4  o mesmo modelo gera as previsões de val-pesos e de teste (SVR/MLP treinados em treino+val-hiper)
  D5  tempo de inferência do sistema completo (ARIMA+SVR+MLP+combinação), tudo em CPU
  D6  todos os modelos avaliados exatamente nos mesmos pontos de teste
  D10 exportação das previsões, pesos, resíduos e cortes temporais
  EKLT reimplementado sem vazamento (treino só no treino, janela real T=6, alinhamento 1 passo)

O conjunto de teste (20% finais) é idêntico ao da rev7.

Uso:
  python pipeline_v2.py                          # rodada principal (ffill, todos os modelos)
  python pipeline_v2.py --preproc time --somente-classicos --saida saida_v2_preproc_time   # E6
  python pipeline_v2.py --barragens 1            # teste rápido
"""

import os
import sys
import time
import copy
import pickle
import random
import argparse
import platform
from itertools import product

# Garante CPU para todos os frameworks (M3: medição padronizada)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from scipy.optimize import nnls, minimize
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
import pmdarima as pm
import tensorflow as tf
import torch
import torch.nn as nn

import pipeline_rev7 as base
from pipeline_rev7 import KGLSTM, SimplifiedNSTBugfix, Metrics, medir_inferencia, SEED

ARQUIVO_DADOS = './Histórico - Volume de Acumulação Barragens RMR - Dez.2025.xlsx'

COMPONENTES = ['ARIMA', 'SVR', 'MLP']
NOME_PROPOSTO = 'Proposto (Ensemble ARIMA,SVR,MLP)'
MODELOS_PRINCIPAIS = [
    NOME_PROPOSTO, 'KG-LSTM-adapt.', 'NST-adapt.', 'EKLT-adapt.',
    'MLP', 'SVR', 'ARIMA', 'MovingAvg', 'Naive',
]


def fixar_sementes():
    np.random.seed(SEED)
    random.seed(SEED)
    tf.random.set_seed(SEED)
    torch.manual_seed(SEED)


def caminho_dados(arquivo):
    """O nome do arquivo pode estar gravado em NFC ou NFD (acentos decompostos)."""
    import unicodedata
    for forma in ('NFC', 'NFD'):
        p = unicodedata.normalize(forma, arquivo)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(arquivo)


# ==============================================================================
# DADOS
# ==============================================================================
class DataHandlerV2:
    def __init__(self, file_path, preproc='ffill'):
        self.file_path = file_path
        self.preproc = preproc
        self.series_dict = {}
        self.relatorio_faltantes = None

    def load_and_process(self):
        raw = pd.read_excel(self.file_path, parse_dates=['Timestamp']).set_index('Timestamp')
        semanal = raw.resample('W').mean()

        if self.preproc == 'ffill':
            # Causal: cada semana sem dado recebe o último valor observado (só passado)
            preenchido = semanal.ffill()
        elif self.preproc == 'time':
            # Igual à rev7: interpolação temporal sobre a série inteira (usa o ponto futuro)
            preenchido = semanal.interpolate(method='time')
        else:
            raise ValueError(self.preproc)

        preenchido = preenchido.dropna().sort_index()
        faltantes = semanal.loc[preenchido.index].isna()
        self.series_dict = {c: preenchido[c] for c in preenchido.columns}

        linhas = []
        for c in preenchido.columns:
            n = len(preenchido)
            n_tr, n_va = int(0.6 * n), int(0.2 * n)
            f = faltantes[c].values
            linhas.append({
                'Barragem': c,
                'Semanas_total': n,
                'Faltantes_total': int(f.sum()),
                'Faltantes_treino': int(f[:n_tr].sum()),
                'Faltantes_validacao': int(f[n_tr:n_tr + n_va].sum()),
                'Faltantes_teste': int(f[n_tr + n_va:].sum()),
            })
        self.relatorio_faltantes = pd.DataFrame(linhas)
        print(f"Dados processados ({self.preproc}). {len(self.series_dict)} séries, {len(preenchido)} semanas.")

    def get_splits(self, name, train_size=0.6, val_size=0.2):
        """Treino / validação / teste — idêntico à rev7 (usado pelos modelos da literatura)."""
        s = self.series_dict[name]
        n = len(s)
        n_tr, n_va = int(train_size * n), int(val_size * n)
        return s[:n_tr], s[n_tr:n_tr + n_va], s[n_tr + n_va:]

    def get_splits4(self, name):
        """Treino / val-hiper / val-pesos / teste. O teste é o mesmo da rev7."""
        train, val, test = self.get_splits(name)
        meio = len(val) // 2
        return train, val[:meio], val[meio:], test


# ==============================================================================
# EKLT — reimplementação sem vazamento
# ==============================================================================
class EKLTNet(nn.Module):
    """Mesma arquitetura do EKLT da rev7 (encoder LSTM + decoder LSTM + MLP raso no
    lugar do KAN), agora alimentada com janelas reais de T passos."""

    def __init__(self, enc_hidden=64, dec_hidden=64, P=1):
        super().__init__()
        self.encoder = nn.LSTM(input_size=1, hidden_size=enc_hidden, batch_first=True)
        self.decoder = nn.LSTM(input_size=1, hidden_size=dec_hidden, batch_first=True)
        self.approx = nn.Sequential(nn.Linear(enc_hidden + dec_hidden, 32), nn.ReLU(), nn.Linear(32, P))

    def forward(self, x):
        enc_out, _ = self.encoder(x)
        dec_out, _ = self.decoder(x)
        fused = torch.cat([enc_out[:, -1, :], dec_out[:, -1, :]], dim=1)
        return self.approx(fused).squeeze(-1)


def janelas(serie, T):
    """X[i] = serie[i:i+T], y[i] = serie[i+T]."""
    X = np.stack([serie[i:i + T] for i in range(len(serie) - T)])
    return X[..., None].astype(np.float32), serie[T:].astype(np.float32)


# ==============================================================================
# MOTOR DE PREVISÃO v2
# ==============================================================================
class ForecastEngineV2(base.ForecastEngine):

    def __init__(self, data_handler):
        super().__init__(data_handler)
        self.registros = []      # uma linha por (barragem, modelo)
        self.prev_teste = {}     # [barragem][modelo] -> array (len(test))
        self.prev_valw = {}      # [barragem][modelo] -> array (len(val_w))
        self.pesos = []          # pesos de cada variante de ensemble
        self.residuos_arima = {}
        self.modelos = {}        # objetos treinados p/ medir o sistema completo

    def _guardar(self, barragem, modelo, prev_teste, extras, prev_valw=None):
        _, _, _, test = self.dh.get_splits4(barragem)
        prev_teste = np.asarray(prev_teste, dtype=float).ravel()
        assert len(prev_teste) == len(test), f"{modelo}/{barragem}: {len(prev_teste)} != {len(test)}"
        self.prev_teste.setdefault(barragem, {})[modelo] = prev_teste
        if prev_valw is not None:
            self.prev_valw.setdefault(barragem, {})[modelo] = np.asarray(prev_valw, dtype=float).ravel()
        metricas = Metrics.calculate_all(test.values, prev_teste)
        self.registros.append({'Barragem': barragem, 'Modelo': modelo, **metricas, **extras})

    # ---------------- baselines ----------------
    def run_naive_v2(self, name):
        train, vh, vw, test = self.dh.get_splits4(name)
        anterior = pd.concat([vw.iloc[-1:], test.iloc[:-1]]).values  # y_hat(t) = y(t-1), sem perder o 1º ponto
        self._guardar(name, 'Naive', anterior, {'Best_Params': 'y(t-1)'})

    def run_moving_average_v2(self, name):
        train, vh, vw, test = self.dh.get_splits4(name)
        melhor_k, melhor_mse = None, np.inf
        hist_vh = pd.concat([train, vh])
        for k in range(2, 13):
            p = hist_vh.rolling(k).mean().shift(1).loc[vh.index]
            mse = mean_squared_error(vh.values, p.values)
            if mse < melhor_mse:
                melhor_k, melhor_mse = k, mse
        completa = pd.concat([train, vh, vw, test])
        p = completa.rolling(melhor_k).mean().shift(1).loc[test.index]
        self._guardar(name, 'MovingAvg', p.values, {'Best_Params': f'k={melhor_k}'})

    # ---------------- componentes do ensemble ----------------
    def run_arima_v2(self, name):
        print(f"  [ARIMA] {name}")
        train, vh, vw, test = self.dh.get_splits4(name)
        t0 = time.perf_counter()
        model = pm.auto_arima(np.log1p(train), seasonal=True, m=52,
                              max_p=3, max_q=3, max_P=1, max_Q=1, max_order=5,
                              approximation=True, stepwise=True,
                              suppress_warnings=True, error_action='ignore')
        t_treino = time.perf_counter() - t0
        self.residuos_arima[name] = pd.Series(np.asarray(model.resid()), index=train.index)

        def rolar(m, serie):
            prev = []
            for x in np.log1p(serie.values):
                prev.append(np.asarray(m.predict(n_periods=1)).ravel()[0])
                m.update(x)
            return np.expm1(prev)

        m = copy.deepcopy(model)
        rolar(m, vh)                       # val-hiper: só atualiza o estado
        p_vw = rolar(m, vw)                # val-pesos: previsões para o NNLS
        m_infer = copy.deepcopy(m)
        t0 = time.perf_counter()
        p_te = rolar(m, test)              # teste: rolling 1 passo (igual à rev7)
        t_lote = time.perf_counter() - t0
        med, dp = medir_inferencia(lambda _: m_infer.predict(n_periods=1), None, repeticoes=100)

        self.modelos.setdefault(name, {})['ARIMA'] = m_infer
        self._guardar(name, 'ARIMA', p_te, {
            'Best_Params': f'{model.order}x{model.seasonal_order}',
            'Tempo_Treino_s': t_treino,
            'Tempo_Inferencia_ms': med * 1000, 'Tempo_Inferencia_dp_ms': dp * 1000,
            'Tempo_Lote_Teste_s': t_lote,
            'Configs_Avaliadas': np.nan,
        }, prev_valw=p_vw)

    def _grid_supervisionado(self, name, nome_modelo, fabrica, combinacoes):
        """Grid em treino -> val-hiper; modelo final em treino+val-hiper prevê val-pesos e teste."""
        print(f"  [{nome_modelo}] {name}")
        train, vh, vw, test = self.dh.get_splits4(name)
        melhor, melhor_mse, n_cfg = None, np.inf, 0
        t0 = time.perf_counter()
        for lag in range(1, 6):
            Xt, yt, Xv, yv, sx, sy = self._prepare_xy(train, vh, lag)
            y_vh = np.expm1(sy.inverse_transform(yv.reshape(-1, 1)).ravel())
            for params in combinacoes:
                n_cfg += 1
                try:
                    m = fabrica(**params).fit(Xt, yt)
                    p = np.expm1(sy.inverse_transform(m.predict(Xv).reshape(-1, 1)).ravel())
                    mse = mean_squared_error(y_vh, p)
                except Exception:
                    continue
                if mse < melhor_mse:
                    melhor_mse, melhor = mse, {**params, 'lag': lag}
        t_busca = time.perf_counter() - t0

        lag = melhor['lag']
        params = {k: v for k, v in melhor.items() if k != 'lag'}
        Xf, yf, Xr, _, sx, sy = self._prepare_xy(pd.concat([train, vh]), pd.concat([vw, test]), lag)
        t0 = time.perf_counter()
        final = fabrica(**params).fit(Xf, yf)
        t_final = time.perf_counter() - t0

        X_te = Xr[len(vw):]
        t0 = time.perf_counter()
        p_resto = np.expm1(sy.inverse_transform(final.predict(Xr).reshape(-1, 1)).ravel())
        _ = final.predict(X_te)
        t_lote = time.perf_counter() - t0
        med, dp = medir_inferencia(lambda x: final.predict(x), X_te[:1], repeticoes=100)

        self.modelos.setdefault(name, {})[nome_modelo] = (final, X_te[:1], sy)
        self._guardar(name, nome_modelo, p_resto[len(vw):], {
            'Best_Params': str(melhor),
            'Tempo_Busca_Grid_s': t_busca, 'Tempo_Treino_Final_s': t_final,
            'Tempo_Treino_s': t_busca + t_final,
            'Tempo_Inferencia_ms': med * 1000, 'Tempo_Inferencia_dp_ms': dp * 1000,
            'Tempo_Lote_Teste_s': t_lote,
            'Configs_Avaliadas': n_cfg,
        }, prev_valw=p_resto[:len(vw)])

    def run_svr_v2(self, name):
        g = self.grids['SVR']
        comb = [dict(kernel=k, C=c, gamma=ga, epsilon=e)
                for k, c, ga, e in product(g['kernels'], g['C'], g['gamma'], g['epsilon'])]
        self._grid_supervisionado(name, 'SVR', SVR, comb)

    def run_mlp_v2(self, name):
        g = self.grids['MLP']
        comb = [dict(hidden_layer_sizes=h, activation=a, alpha=al, learning_rate_init=lr,
                     early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                     max_iter=1000, random_state=SEED)
                for h, a, al, lr in product(g['hidden'], g['activation'], g['alpha'], g['lr'])]
        self._grid_supervisionado(name, 'MLP', MLPRegressor, comb)

    # ---------------- ensembles ----------------
    @staticmethod
    def pesos_nnls(P, y, modo):
        w_bruto, _ = nnls(P, y)
        soma = w_bruto.sum()
        if modo == 'bruto':
            return w_bruto, soma
        if modo == 'normalizado':                       # rev7: normaliza depois
            return (w_bruto / soma if soma > 0 else np.full(P.shape[1], 1 / P.shape[1])), soma
        if modo == 'restrito':                          # w >= 0 e soma = 1 durante a otimização
            k = P.shape[1]
            esc = np.abs(y).mean()
            f = lambda w: np.sum((((P @ w) - y) / esc) ** 2)
            res = minimize(f, np.full(k, 1 / k), method='SLSQP', bounds=[(0, 1)] * k,
                           constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}],
                           options={'ftol': 1e-12, 'maxiter': 1000})
            return res.x, soma
        if modo == 'media':
            return np.full(P.shape[1], 1 / P.shape[1]), soma
        raise ValueError(modo)

    def run_ensembles_v2(self, name):
        _, _, vw, _ = self.dh.get_splits4(name)
        variantes = [
            (NOME_PROPOSTO, COMPONENTES, 'normalizado'),
            ('Ens NNLS-restrito (ARIMA,SVR,MLP)', COMPONENTES, 'restrito'),
            ('Ens NNLS-bruto (ARIMA,SVR,MLP)', COMPONENTES, 'bruto'),
            ('Ens Media simples (ARIMA,SVR,MLP)', COMPONENTES, 'media'),
            ('Ens NNLS (ARIMA,SVR)', ['ARIMA', 'SVR'], 'normalizado'),
            ('Ens NNLS (ARIMA,MLP)', ['ARIMA', 'MLP'], 'normalizado'),
            ('Ens NNLS (SVR,MLP)', ['SVR', 'MLP'], 'normalizado'),
        ]
        for nome, comps, modo in variantes:
            P_vw = np.column_stack([self.prev_valw[name][c] for c in comps])
            P_te = np.column_stack([self.prev_teste[name][c] for c in comps])
            t0 = time.perf_counter()
            w, soma_bruta = self.pesos_nnls(P_vw, vw.values, modo)
            t_comb = time.perf_counter() - t0
            med, dp = medir_inferencia(lambda x: np.dot(x, w), P_te[:1], repeticoes=100)
            self.pesos.append({'Barragem': name, 'Ensemble': nome, 'Modo': modo,
                               **{f'w_{c}': w[i] for i, c in enumerate(comps)},
                               'Soma_pesos_NNLS_bruto': soma_bruta})
            extras = {'Best_Params': f'{modo}: ' + ', '.join(f'{c}={w[i]:.4f}' for i, c in enumerate(comps)),
                      'Tempo_Treino_Ensemble_s': t_comb,
                      'Tempo_Inferencia_Combinacao_ms': med * 1000}
            if nome == NOME_PROPOSTO:
                extras.update(self._custo_sistema(name, w, t_comb))
            self._guardar(name, nome, P_te @ w, extras)

    def _custo_sistema(self, name, w, t_comb):
        """D5: custo do sistema completo = ARIMA + SVR + MLP + combinação."""
        m = self.modelos[name]
        arima = m['ARIMA']
        svr, x_s, sy_s = m['SVR']
        mlp, x_m, sy_m = m['MLP']

        def uma_previsao(_):
            a = np.expm1(np.asarray(arima.predict(n_periods=1)).ravel()[0])
            s = np.expm1(sy_s.inverse_transform(svr.predict(x_s).reshape(-1, 1)).ravel()[0])
            p = np.expm1(sy_m.inverse_transform(mlp.predict(x_m).reshape(-1, 1)).ravel()[0])
            return w[0] * a + w[1] * s + w[2] * p

        med, dp = medir_inferencia(uma_previsao, None, repeticoes=100)
        regs = {r['Modelo']: r for r in self.registros if r['Barragem'] == name}
        return {
            'Tempo_Inferencia_ms': med * 1000, 'Tempo_Inferencia_dp_ms': dp * 1000,
            'Tempo_Treino_s': sum(regs[c]['Tempo_Treino_s'] for c in COMPONENTES) + t_comb,
            'Tempo_Lote_Teste_s': sum(regs[c]['Tempo_Lote_Teste_s'] for c in COMPONENTES),
            'Configs_Avaliadas': sum(regs[c]['Configs_Avaliadas'] for c in ['SVR', 'MLP']),
        }

    # ---------------- literatura ----------------
    def _rodar_keras(self, name, nome, lags, construtor, params):
        print(f"  [{nome}] {name}")
        train, val, test = self.dh.get_splits(name)
        Xt, yt, Xv, yv, sx, sy = self._prepare_xy(train, val, lags)
        Xt, Xv = Xt.reshape(-1, lags, 1), Xv.reshape(-1, lags, 1)
        tf.random.set_seed(SEED)
        model = construtor()
        t0 = time.perf_counter()
        model.fit(Xt, yt, Xv, yv)
        t_treino = time.perf_counter() - t0
        _, _, X_te, _, _, _ = self._prepare_xy(pd.concat([train, val]), test, lags, scaler_x=sx, scaler_y=sy)
        X_te = X_te.reshape(-1, lags, 1)
        t0 = time.perf_counter()
        p = np.expm1(sy.inverse_transform(model.predict(X_te).reshape(-1, 1)).ravel())
        t_lote = time.perf_counter() - t0
        # .predict() do Keras tem custo fixo alto por chamada (overhead do framework, ~50 ms);
        # a chamada direta model(x) mede o custo do modelo em si. As duas são registradas.
        med_pred, _ = medir_inferencia(lambda x: model.predict(x), X_te[:1], repeticoes=100)
        x1 = tf.constant(X_te[:1], dtype=tf.float32)
        model.model(x1, training=False)
        med, dp = medir_inferencia(lambda x: model.model(x, training=False), x1, repeticoes=100)
        self._guardar(name, nome, p, {
            'Best_Params': params, 'Tempo_Treino_s': t_treino,
            'Tempo_Inferencia_ms': med * 1000, 'Tempo_Inferencia_dp_ms': dp * 1000,
            'Tempo_Inferencia_keras_predict_ms': med_pred * 1000,
            'Tempo_Lote_Teste_s': t_lote, 'Configs_Avaliadas': 1,
        })

    def run_kglstm_v2(self, name):
        self._rodar_keras(name, 'KG-LSTM-adapt.', 3,
                          lambda: KGLSTM(units=128, lr=0.001, epochs=150, batch_size=4),
                          'LSTM(128), lags=3, Adam 1e-3, batch=4, 150 épocas, perda MSE')

    def run_nst_v2(self, name):
        self._rodar_keras(name, 'NST-adapt.', 6,
                          lambda: SimplifiedNSTBugfix(d_model=32, num_heads=4, num_layers=2, epochs=100, batch_size=16),
                          'd_model=32, heads=4, 2 camadas, lags=6, batch=16, 100 épocas, com de-normalização')

    def run_eklt_v2(self, name, T=6, epocas=50, batch=32):
        print(f"  [EKLT-adapt.] {name}")
        train, val, test = self.dh.get_splits(name)
        sc = StandardScaler().fit(np.log1p(train.values).reshape(-1, 1))   # só treino
        z = lambda s: sc.transform(np.log1p(s.values).reshape(-1, 1)).ravel()

        X_tr, y_tr = janelas(z(train), T)
        completa = z(pd.concat([train, val, test]))
        X_all, _ = janelas(completa, T)
        X_te = X_all[-len(test):]          # janelas com valores reais anteriores a cada semana de teste

        torch.manual_seed(SEED)
        net = EKLTNet()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        perda = nn.MSELoss()
        Xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
        g = torch.Generator().manual_seed(SEED)
        t0 = time.perf_counter()
        net.train()
        for _ in range(epocas):
            for idx in torch.randperm(len(Xt), generator=g).split(batch):
                opt.zero_grad()
                loss = perda(net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        t_treino = time.perf_counter() - t0

        net.eval()
        X_te_t = torch.tensor(X_te)
        with torch.no_grad():
            t0 = time.perf_counter()
            pz = net(X_te_t).numpy()
            t_lote = time.perf_counter() - t0

            def uma(x):
                with torch.no_grad():
                    return net(x)
            med, dp = medir_inferencia(uma, X_te_t[:1], repeticoes=100)
        p = np.expm1(sc.inverse_transform(pz.reshape(-1, 1)).ravel())
        self._guardar(name, 'EKLT-adapt.', p, {
            'Best_Params': f'T={T}, enc=64, dec=64, MLP raso no lugar do KAN, Adam 1e-3, batch={batch}, {epocas} épocas',
            'Tempo_Treino_s': t_treino,
            'Tempo_Inferencia_ms': med * 1000, 'Tempo_Inferencia_dp_ms': dp * 1000,
            'Tempo_Lote_Teste_s': t_lote, 'Configs_Avaliadas': 1,
        })

    # ---------------- persistência ----------------
    def estado_barragem(self, name):
        return {
            'registros': [r for r in self.registros if r['Barragem'] == name],
            'prev_teste': self.prev_teste.get(name, {}),
            'prev_valw': self.prev_valw.get(name, {}),
            'pesos': [p for p in self.pesos if p['Barragem'] == name],
            'residuos_arima': self.residuos_arima.get(name),
        }

    def carregar_estado(self, name, est):
        self.registros += est['registros']
        self.prev_teste[name] = est['prev_teste']
        self.prev_valw[name] = est['prev_valw']
        self.pesos += est['pesos']
        if est['residuos_arima'] is not None:
            self.residuos_arima[name] = est['residuos_arima']


# ==============================================================================
# EXPORTAÇÃO
# ==============================================================================
def ambiente():
    import sklearn, scipy, statsmodels
    try:
        import subprocess
        cpu = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'],
            text=True).strip()
    except Exception:
        cpu = platform.processor()
    import psutil
    return pd.DataFrame([
        ('CPU', cpu),
        ('Núcleos físicos / lógicos', f'{psutil.cpu_count(False)} / {psutil.cpu_count(True)}'),
        ('RAM (GB)', round(psutil.virtual_memory().total / 1024 ** 3, 1)),
        ('Sistema', platform.platform()),
        ('Python', platform.python_version()),
        ('Dispositivo', 'CPU para todos os modelos (CUDA desabilitado)'),
        ('numpy', np.__version__), ('pandas', pd.__version__), ('scikit-learn', sklearn.__version__),
        ('scipy', scipy.__version__), ('statsmodels', statsmodels.__version__),
        ('pmdarima', pm.__version__), ('tensorflow', tf.__version__), ('torch', torch.__version__),
        ('Semente', SEED),
    ], columns=['Item', 'Valor'])


def exportar(engine, dh, saida):
    met = pd.DataFrame(engine.registros)
    pesos = pd.DataFrame(engine.pesos)

    cortes = []
    for b in dh.series_dict:
        tr, vh, vw, te = dh.get_splits4(b)
        for nome, s in [('Treino', tr), ('Val-hiper', vh), ('Val-pesos', vw), ('Teste', te)]:
            cortes.append({'Barragem': b, 'Particao': nome, 'Inicio': s.index[0].date(),
                           'Fim': s.index[-1].date(), 'Semanas': len(s)})

    linhas_te, linhas_vw = [], []
    for b, d in engine.prev_teste.items():
        te = dh.get_splits4(b)[3]
        for m, p in d.items():
            linhas_te.append(pd.DataFrame({'Data': te.index, 'Barragem': b, 'Modelo': m,
                                           'Real': te.values, 'Previsto': p}))
    for b, d in engine.prev_valw.items():
        vw = dh.get_splits4(b)[2]
        for m, p in d.items():
            linhas_vw.append(pd.DataFrame({'Data': vw.index, 'Barragem': b, 'Modelo': m,
                                           'Real': vw.values, 'Previsto': p}))
    pd.concat(linhas_te).to_csv(os.path.join(saida, 'previsoes_teste.csv'), index=False)
    if linhas_vw:
        pd.concat(linhas_vw).to_csv(os.path.join(saida, 'previsoes_valpesos.csv'), index=False)
    pd.DataFrame(dh.series_dict).to_csv(os.path.join(saida, 'serie_semanal.csv'))
    if engine.residuos_arima:
        pd.DataFrame(engine.residuos_arima).to_csv(os.path.join(saida, 'residuos_arima_treino.csv'))

    with pd.ExcelWriter(os.path.join(saida, 'metricas_v2.xlsx'), engine='openpyxl') as w:
        met.to_excel(w, sheet_name='Metricas', index=False)
        if not pesos.empty:
            pesos.to_excel(w, sheet_name='Pesos', index=False)
        dh.relatorio_faltantes.to_excel(w, sheet_name='Faltantes', index=False)
        pd.DataFrame(cortes).to_excel(w, sheet_name='Cortes', index=False)
        ambiente().to_excel(w, sheet_name='Ambiente', index=False)
    print(f"Resultados exportados em {saida}")


# ==============================================================================
# EXECUÇÃO
# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preproc', choices=['ffill', 'time'], default='ffill')
    ap.add_argument('--somente-classicos', action='store_true')
    ap.add_argument('--barragens', type=int, default=None)
    ap.add_argument('--saida', default='saida_v2')
    args = ap.parse_args()

    os.makedirs(os.path.join(args.saida, 'checkpoints'), exist_ok=True)
    fixar_sementes()
    dh = DataHandlerV2(caminho_dados(ARQUIVO_DADOS), preproc=args.preproc)
    dh.load_and_process()
    engine = ForecastEngineV2(dh)
    barragens = list(dh.series_dict)[:args.barragens]

    if not args.somente_classicos:
        print("Aquecimento (descartado)...")
        engine.run_kglstm_v2(barragens[0])
        engine.registros.clear()
        engine.prev_teste.clear()

    for b in barragens:
        ck = os.path.join(args.saida, 'checkpoints', f'{b}.pkl')
        if os.path.exists(ck):
            with open(ck, 'rb') as f:
                engine.carregar_estado(b, pickle.load(f))
            print(f"{b}: carregado do checkpoint")
            continue
        print(f"\n=== {b} ===")
        fixar_sementes()
        engine.run_naive_v2(b)
        engine.run_moving_average_v2(b)
        engine.run_arima_v2(b)
        engine.run_svr_v2(b)
        engine.run_mlp_v2(b)
        engine.run_ensembles_v2(b)
        if not args.somente_classicos:
            engine.run_kglstm_v2(b)
            engine.run_nst_v2(b)
            engine.run_eklt_v2(b)
        with open(ck, 'wb') as f:
            pickle.dump(engine.estado_barragem(b), f)
        engine.modelos.pop(b, None)

    exportar(engine, dh, args.saida)

    met = pd.DataFrame(engine.registros)
    tab = met[met['Modelo'].isin(MODELOS_PRINCIPAIS)].pivot(index='Modelo', columns='Barragem', values='MAPE (%)')
    print("\nMAPE (%) — modelos principais")
    print(tab.round(3).to_string())


if __name__ == '__main__':
    main()
