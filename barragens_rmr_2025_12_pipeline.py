"""
Pipeline de previsão de volume de barragens (RMR) — ARIMA, SVR, MLP, Ensemble (NNLS)
e reprodução dos modelos de literatura KG-LSTM, NST e EKLT.

Testado com Python 3.11. Protocolo experimental completo, hiperparâmetros e
discussão de fidelidade de implementação: Capítulos 3 e 4 da dissertação.
"""

# ==============================================================================
# 1. IMPORTAÇÃO DAS BIBLIOTECAS
# ==============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from itertools import product
from tqdm import tqdm
import copy
import random

# --- Modelos Clássicos & Métricas ---
import pmdarima as pm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from scipy.optimize import nnls

# --- Modelos da Literatura: KG-LSTM / NST / EKLT ---
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, Dense, Input, LayerNormalization, MultiHeadAttention,
    Dropout, GlobalAveragePooling1D
)
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
import torch
import torch.nn as nn

# ==============================================================================
# 2. CONFIGURAÇÕES GLOBAIS E REPRODUTIBILIDADE (SEEDS)
# ==============================================================================
warnings.filterwarnings('ignore')
plt.rcParams['figure.figsize'] = (15, 6)
sns.set_style("whitegrid")

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

# ==============================================================================
# 3. ENSEMBLE LEARNER
# ==============================================================================
class EnsembleLearner:
    def fit_predict_static(self, X_val, y_val, X_test):
        X_v = np.array(X_val)
        y_v = np.array(y_val)
        X_t = np.array(X_test)

        try:
            weights, _ = nnls(X_v, y_v)
            soma = np.sum(weights)
            if soma > 0:
                weights = weights / soma
            pred_test = np.dot(X_t, weights)
            return pred_test

        except Exception as e:
            print(f"⚠️ Erro no NNLS: {e}. Usando média simples.")
            return np.mean(X_t, axis=1)

# ==============================================================================
# 4. UTILITÁRIOS E CLASSES P/ MODELOS DA LITERATURA
# ==============================================================================

class Metrics:
    @staticmethod
    def mape(y_true, y_pred):
        y_true, y_pred = np.array(y_true), np.array(y_pred); mask = y_true != 0
        if mask.sum() == 0: return np.nan
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    @staticmethod
    def calculate_all(y_true, y_pred):
        y_pred = np.maximum(y_pred, 0); L = min(len(y_true), len(y_pred)); y_true = y_true[:L]; y_pred = y_pred[:L]
        return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mean_squared_error(y_true, y_pred), "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)), "MAPE (%)": Metrics.mape(y_true, y_pred)}

def create_lags(data, lags=1):
    df = pd.DataFrame({'original': data});
    for i in range(1, lags + 1): df[f'lag_{i}'] = df['original'].shift(i)
    return df.dropna()

class KGLSTM:
    def __init__(self, units=128, lr=0.001, epochs=150, batch_size=4):
        self.units = units
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None

    def build(self, input_shape):
        model = Sequential([
            LSTM(self.units, input_shape=input_shape),
            Dense(1)
        ])

        model.compile(
            optimizer=Adam(learning_rate=self.lr),
            loss='mse'
        )

        self.model = model

    def fit(self, X_train, y_train, X_val, y_val):
        self.build((X_train.shape[1], X_train.shape[2]))

        self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0
        )

    def predict(self, X):
        return self.model.predict(X, verbose=0).ravel()

class SimplifiedNST:

    def __init__(
        self,
        d_model=32,
        num_heads=4,
        ff_dim=64,
        num_layers=2,
        dropout=0.1,
        lr=1e-3,
        epochs=100,
        batch_size=16
    ):
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None

    def non_stationary_norm(self, x):
        mean = tf.reduce_mean(x, axis=1, keepdims=True)
        std = tf.math.reduce_std(x, axis=1, keepdims=True) + 1e-6
        return (x - mean) / std

    def transformer_block(self, x):
        attn = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.d_model // self.num_heads
        )(x, x)

        attn = Dropout(self.dropout)(attn)
        x = LayerNormalization()(x + attn)

        # Feedforward
        ff = Dense(self.ff_dim, activation="relu")(x)
        ff = Dense(self.d_model)(ff)
        ff = Dropout(self.dropout)(ff)

        return LayerNormalization()(x + ff)

    def build(self, input_shape):
        inp = Input(shape=input_shape)

        # Estatísticas da própria janela, para a de-normalização da saída
        mean = tf.keras.layers.Lambda(
            lambda t: tf.squeeze(tf.reduce_mean(t, axis=1, keepdims=True), axis=1)
        )(inp)
        std = tf.keras.layers.Lambda(
            lambda t: tf.squeeze(tf.math.reduce_std(t, axis=1, keepdims=True) + 1e-6, axis=1)
        )(inp)

        x = tf.keras.layers.Lambda(self.non_stationary_norm)(inp)

        x = Dense(self.d_model)(x)

        for _ in range(self.num_layers):
            x = self.transformer_block(x)

        x = GlobalAveragePooling1D()(x)

        out_norm = Dense(1)(x)

        # De-normalização: devolve a previsão para a escala da janela
        out = tf.keras.layers.Add()([
            tf.keras.layers.Multiply()([out_norm, std]),
            mean
        ])

        model = Model(inp, out)
        model.compile(
            optimizer=Adam(learning_rate=self.lr),
            loss="mse"
        )
        self.model = model

    def fit(self, X_train, y_train, X_val, y_val):
        self.build(X_train.shape[1:])

        self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0
        )

    def predict(self, X):
        return self.model.predict(X, verbose=0).ravel()

class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_features)
        )

    def forward(self, x):
        return self.net(x)

class KAN(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

class EKLT(nn.Module):
    def __init__(self, X, y, T, P,
                 encoder_num_hidden,
                 decoder_num_hidden,
                 batch_size,
                 learning_rate,
                 epochs,
                 parallel=False):
        super().__init__()

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.T = T
        self.P = P
        self.epochs = epochs
        self.batch_size = batch_size

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.X = self.X.to(self.device)
        self.y = self.y.to(self.device)

        self.encoder = nn.LSTM(
            input_size=X.shape[1],
            hidden_size=encoder_num_hidden,
            batch_first=True
        ).to(self.device)

        self.decoder = nn.LSTM(
            input_size=1,
            hidden_size=decoder_num_hidden,
            batch_first=True
        ).to(self.device)

        self.approx = nn.Sequential(
            nn.Linear(encoder_num_hidden + decoder_num_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, P)
        ).to(self.device)

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) +
            list(self.decoder.parameters()) +
            list(self.approx.parameters()),
            lr=learning_rate
        )

    def train(self):
        n = self.X.shape[0] - self.T - self.P
        for _ in range(self.epochs):
            self.optimizer.zero_grad()

            X_seq = self.X[:n].unsqueeze(1)
            y_hist = self.y[:n].unsqueeze(1).unsqueeze(-1)

            enc_out, _ = self.encoder(X_seq)
            dec_out, _ = self.decoder(y_hist)

            fused = torch.cat([enc_out[:, -1, :], dec_out[:, -1, :]], dim=1)
            y_pred = self.approx(fused).squeeze()

            y_true = self.y[self.T:self.T + y_pred.shape[0]]

            loss = self.criterion(y_pred, y_true)
            loss.backward()
            self.optimizer.step()

    def test(self, on_train=False):
        with torch.no_grad():
            n = self.X.shape[0] - self.T - self.P

            X_seq = self.X[:n].unsqueeze(1)
            y_hist = self.y[:n].unsqueeze(1).unsqueeze(-1)

            enc_out, _ = self.encoder(X_seq)
            dec_out, _ = self.decoder(y_hist)

            fused = torch.cat(
                [enc_out[:, -1, :], dec_out[:, -1, :]],
                dim=1
            )

            y_pred = self.approx(fused).squeeze()
            return y_pred.cpu().numpy()

class DataHandler:
    def __init__(self, file_path):
        self.file_path = file_path; self.raw_data = None; self.data_weekly = None; self.series_dict = {}
    def load_and_process(self):
        print("📥 Carregando e processando dados...");
        try: self.raw_data = pd.read_excel(self.file_path, parse_dates=['Timestamp']).set_index('Timestamp')
        except Exception as e: raise FileNotFoundError(f"Erro ao ler arquivo: {e}")
        self.data_weekly = self.raw_data.resample('W').mean().interpolate(method='time').dropna().sort_index()
        self.series_dict = {col: self.data_weekly[col] for col in self.data_weekly.columns}
        print(f"✅ Dados processados. {len(self.series_dict)} séries identificadas.")
    def get_splits(self, series_name, train_size=0.6, val_size=0.2):
        series = self.series_dict[series_name]; n = len(series); n_train = int(train_size * n); n_val = int(val_size * n)
        return series[:n_train], series[n_train:n_train+n_val], series[n_train+n_val:]

# ==============================================================================
# 5. FORECAST ENGINE
# ==============================================================================

class ForecastEngine:
    def __init__(self, data_handler):
        self.dh = data_handler
        self.results = []
        self.best_predictions = {}
        self.best_predictions_mse = {}
        self.preds_val = {}
        self.preds_test = {}
        self.y_val_true = {}
        self.y_test_true = {}

        self.grids = {
            'SVR': {
                'lags': range(1, 6),
                'kernels': ['rbf'],
                'C': (10.0)**np.arange(-2, 3, 1),
                'gamma': (10.0)**np.arange(-5, 3, 1),
                'epsilon': (10.0)**np.arange(-4, -1, 1)
                },
            'MLP': {
                'lags': range(1, 6),
                'hidden': [(50,), (100,), (50,50)],
                'activation': ['relu'],
                'alpha': [1e-5, 1e-4, 1e-3],
                'lr': [1e-4, 1e-3]
                }
        }

    def _prepare_xy(self, s_train, s_val, lags, scaler_x=None, scaler_y=None):
        full = pd.concat([s_train, s_val]); log_s = np.log1p(full); df = create_lags(log_s, lags)
        n_train = len(s_train) - lags
        if n_train < 0: n_train = 0
        X = df.drop(columns='original').values; y = df['original'].values
        Xt, Xv = X[:n_train], X[n_train:]; yt, yv = y[:n_train], y[n_train:]
        if not scaler_x: scaler_x = StandardScaler().fit(Xt); scaler_y = StandardScaler().fit(yt.reshape(-1,1))
        return (scaler_x.transform(Xt), scaler_y.transform(yt.reshape(-1,1)).ravel(),
                scaler_x.transform(Xv), scaler_y.transform(yv.reshape(-1,1)).ravel(), scaler_x, scaler_y)

    def _store_for_ensemble(self, barragem, model_name, y_val_pred, y_test_pred, y_val_true, y_test_true):
        if barragem not in self.preds_val: self.preds_val[barragem] = {}
        if barragem not in self.preds_test: self.preds_test[barragem] = {}
        self.y_val_true[barragem] = y_val_true
        self.y_test_true[barragem] = y_test_true
        self.preds_val[barragem][model_name] = y_val_pred
        self.preds_test[barragem][model_name] = y_test_pred

    def _update_tracker(self, barragem, model_name, y_true, y_pred, metrics):
        mape = metrics['MAPE (%)']; L = min(len(y_true), len(y_pred))
        if (barragem not in self.best_predictions) or (mape < self.best_predictions[barragem]['mape']):
            self.best_predictions[barragem] = {'model': model_name, 'y_true': y_true[:L], 'y_pred': y_pred[:L], 'mape': mape}
        mse = metrics['MSE']
        if (barragem not in self.best_predictions_mse) or (mse < self.best_predictions_mse[barragem]['mse']):
            self.best_predictions_mse[barragem] = {'model': model_name, 'y_true': y_true[:L], 'y_pred': y_pred[:L], 'mse': mse}

    # ==============================================================================
    # 5.1 MODELOS
    # ==============================================================================

    def run_naive(self, name):
        print(f"⚙️ [NAIVE] {name}...")
        train, val, test = self.dh.get_splits(name)
        # Previsão ingênua: y_hat(t) = y(t-1)
        y_true = test.values[1:]
        preds = test.shift(1).dropna().values

        metrics = Metrics.calculate_all(y_true, preds)

        self.results.append({
            'Barragem': name,
            'Modelo': 'Naive',
            'Best_Params': 'y(t-1)',
            **metrics
        })

        self._update_tracker(name, 'Naive', y_true, preds, metrics)

    def run_moving_average(self, name):
        print(f"⚙️ [MOVING AVG] {name}...")
        train, val, test = self.dh.get_splits(name)

        best_mse = np.inf
        best_k = None

        # Testa janelas de 2 até 12
        for k in range(2, 13):
            preds_val = val.rolling(k).mean().shift(1).dropna()
            y_val = val.loc[preds_val.index]

            if len(preds_val) < 5:
                continue

            mse = mean_squared_error(y_val.values, preds_val.values)

            if mse < best_mse:
                best_mse = mse
                best_k = k

        if best_k is None:
            return

        trainval = pd.concat([train, val])
        preds_test = test.copy()

        full_series = pd.concat([trainval, test])
        preds = full_series.rolling(best_k).mean().shift(1)
        preds_test = preds.loc[test.index].dropna()
        y_true = test.loc[preds_test.index]

        metrics = Metrics.calculate_all(y_true.values, preds_test.values)

        self.results.append({
            'Barragem': name,
            'Modelo': f'MovingAvg',
            'Best_Params': f'k={best_k}',
            **metrics
        })

        self._update_tracker(name, 'MovingAvg', y_true.values, preds_test.values, metrics)


    def run_arima(self, barragem_name):
        print(f"⚙️ [ARIMA] {barragem_name}...")
        train, val, test = self.dh.get_splits(barragem_name)

        try:
            model = pm.auto_arima(
                np.log1p(train),
                seasonal=True,
                m=52,
                max_p=3, max_q=3, max_P=1, max_Q=1, max_order=5,
                approximation=True,
                stepwise=True,
                suppress_warnings=True,
                error_action='ignore'
            )

            preds_val_log = []
            model_val = copy.deepcopy(model)

            for x_real in np.log1p(val.values):
                fc = np.asarray(model_val.predict(n_periods=1)).ravel()[0]
                preds_val_log.append(fc)
                model_val.update(x_real)

            preds_val = np.expm1(preds_val_log)
            y_val_true = val.values

            preds_test_log = []
            model_test = copy.deepcopy(model_val)

            for x_real in np.log1p(test.values):
                fc = np.asarray(model_test.predict(n_periods=1)).ravel()[0]
                preds_test_log.append(fc)
                model_test.update(x_real)

            preds_test = np.expm1(preds_test_log)
            y_test_true = test.values

            metrics = Metrics.calculate_all(y_test_true, preds_test)

            self.results.append({
                'Barragem': barragem_name,
                'Modelo': 'ARIMA',
                'Best_Params': 'Auto (Rolling 1-step)',
                **metrics
            })

            self._update_tracker(barragem_name, 'ARIMA', y_test_true, preds_test, metrics)

            self._store_for_ensemble(
                barragem_name,
                'ARIMA',
                preds_val,
                preds_test,
                y_val_true,
                y_test_true
            )

        except Exception as e:
            print(f"❌ Erro ARIMA: {e}")
            import traceback
            traceback.print_exc()

    def run_svr(self, name):
        print(f"⚙️ [SVR] Otimizando {name}...")
        train, val, test = self.dh.get_splits(name)
        best_mse = np.inf
        best_p = {} # Dicionário para guardar C, gamma, epsilon e lag

        grid = self.grids['SVR']

        # --- 1. Grid Search (Treino vs Validação) ---
        for l in grid['lags']:
            try:
                Xt, yt, Xv, yv, sx, sy = self._prepare_xy(train, val, l, scaler_x=None)
            except: continue

            for kernel, C, g, e in product(grid['kernels'], grid['C'], grid['gamma'], grid['epsilon']):
                m = SVR(kernel=kernel, C=C, gamma=g, epsilon=e)
                m.fit(Xt, yt)

                # Previsão na Validação
                pred_val_scaled = m.predict(Xv).reshape(-1, 1)
                pred_val = np.expm1(sy.inverse_transform(pred_val_scaled)).ravel()
                y_val_real = np.expm1(sy.inverse_transform(yv.reshape(-1, 1)).ravel())

                mse_val = mean_squared_error(y_val_real, pred_val)

                if mse_val < best_mse:
                    best_mse = mse_val
                    best_p = {'kernel': kernel, 'C': C, 'gamma': g, 'epsilon': e, 'lag': l}
                    best_val_pred = pred_val
                    best_val_true = y_val_real

        if not best_p: return

        trainval = pd.concat([train, val])

        Xt_final, yt_final, X_test, y_test_scaled, sx, sy = self._prepare_xy(trainval, test, best_p['lag'], scaler_x=None)

        final_model = SVR(kernel=best_p['kernel'], C=best_p['C'], gamma=best_p['gamma'], epsilon=best_p['epsilon'])
        final_model.fit(Xt_final, yt_final)

        preds_test_scaled = final_model.predict(X_test).reshape(-1, 1)
        preds_test = np.expm1(sy.inverse_transform(preds_test_scaled)).ravel()
        y_test_real = np.expm1(sy.inverse_transform(y_test_scaled.reshape(-1,1)).ravel())

        metrics = Metrics.calculate_all(y_test_real, preds_test)
        self.results.append({'Barragem': name, 'Modelo': 'SVR', 'Best_Params': str(best_p), **metrics})
        self._update_tracker(name, 'SVR', y_test_real, preds_test, metrics)
        self._store_for_ensemble(name, 'SVR', best_val_pred, preds_test, best_val_true, y_test_real)

    def run_mlp(self, name):
        print(f"⚙️ [MLP] Otimizando {name}...")
        train, val, test = self.dh.get_splits(name)
        best_mse = np.inf
        best_p = {}

        grid = self.grids['MLP']

        for l in grid['lags']:
            try: Xt, yt, Xv, yv, sx, sy = self._prepare_xy(train, val, l)
            except: continue

            for h, act, alph, lr in product(grid['hidden'], grid['activation'], grid['alpha'], grid['lr']):
                m = MLPRegressor(hidden_layer_sizes=h, activation=act, alpha=alph, learning_rate_init=lr,
                                early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                                max_iter=1000, random_state=42)
                try:
                    m.fit(Xt, yt)
                    pred_val = np.expm1(sy.inverse_transform(m.predict(Xv).reshape(-1,1)).ravel())
                    y_val_real = np.expm1(sy.inverse_transform(yv.reshape(-1,1)).ravel())

                    mse_val = mean_squared_error(y_val_real, pred_val)
                    if mse_val < best_mse:
                        best_mse = mse_val
                        best_p = {'h': h, 'act': act, 'alpha': alph, 'lr': lr, 'lag': l}
                        best_val_pred = pred_val
                        best_val_true = y_val_real
                except: continue

        if not best_p: return

        trainval = pd.concat([train, val])
        Xt_final, yt_final, X_test, y_test_scaled, sx, sy = self._prepare_xy(trainval, test, best_p['lag'])

        final_model = MLPRegressor(hidden_layer_sizes=best_p['h'], activation=best_p['act'],
                                  alpha=best_p['alpha'], learning_rate_init=best_p['lr'],
                                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                                  max_iter=1000, random_state=42)
        final_model.fit(Xt_final, yt_final)

        preds_test = np.expm1(sy.inverse_transform(final_model.predict(X_test).reshape(-1,1)).ravel())
        y_test_real = np.expm1(sy.inverse_transform(y_test_scaled.reshape(-1,1)).ravel())

        metrics = Metrics.calculate_all(y_test_real, preds_test)
        self.results.append({'Barragem': name, 'Modelo': 'MLP', 'Best_Params': str(best_p), **metrics})
        self._update_tracker(name, 'MLP', y_test_real, preds_test, metrics)
        self._store_for_ensemble(name, 'MLP', best_val_pred, preds_test, best_val_true, y_test_real)

    def run_proposed_ensemble(self, name):
        combo_models = ['ARIMA', 'SVR', 'MLP']
        combo_name = 'Ensemble ARIMA,SVR,MLP'

        print(f"🤖 [{combo_name}] {name}...")

        if name not in self.preds_val:
            return

        available = [m for m in combo_models if m in self.preds_val[name]]
        if len(available) < 2:
            print(f"⚠️ Ensemble inválido: {available}")
            return

        y_val_true = self.y_val_true[name]
        y_test_true = self.y_test_true[name]

        min_len_val = min(len(y_val_true), *(len(self.preds_val[name][m]) for m in available))
        min_len_test = min(len(y_test_true), *(len(self.preds_test[name][m]) for m in available))

        X_val = np.column_stack([self.preds_val[name][m][-min_len_val:] for m in available])
        X_test = np.column_stack([self.preds_test[name][m][-min_len_test:] for m in available])

        learner = EnsembleLearner()
        preds = learner.fit_predict_static(X_val, y_val_true[-min_len_val:], X_test)
        preds = np.maximum(preds, 0)

        metrics = Metrics.calculate_all(y_test_true[-min_len_test:], preds)

        self.results.append({
            'Barragem': name,
            'Modelo': 'Proposto (Ensemble ARIMA,SVR,MLP)',
            'Best_Params': 'NNLS(ARIMA,SVR,MLP)',
            **metrics
        })

        self._update_tracker(name, 'Proposto (Ensemble ARIMA,SVR,MLP)', y_test_true[-min_len_test:], preds, metrics)


    def run_kglstm_literature(self, name):
        print(f"⚙️ [KG-LSTM (lit)] {name}...")

        train, val, test = self.dh.get_splits(name)

        # usa mesmos lags do MLP/SVR para consistência
        lags = 3

        Xt, yt, Xv, yv, sx, sy = self._prepare_xy(train, val, lags)

        # reshape para LSTM
        Xt = Xt.reshape(Xt.shape[0], lags, 1)
        Xv = Xv.reshape(Xv.shape[0], lags, 1)

        model = KGLSTM(units=128, lr=0.001, epochs=150, batch_size=4)
        model.fit(Xt, yt, Xv, yv)

        # Teste
        trainval = pd.concat([train, val])
        Xt_f, yt_f, X_test, y_test_scaled, _, _ = self._prepare_xy(
            trainval, test, lags, scaler_x=sx, scaler_y=sy
        )

        X_test = X_test.reshape(X_test.shape[0], lags, 1)

        preds_test = np.expm1(sy.inverse_transform(model.predict(X_test).reshape(-1,1))).ravel()
        y_test_real = np.expm1(sy.inverse_transform(y_test_scaled.reshape(-1,1))).ravel()

        metrics = Metrics.calculate_all(y_test_real, preds_test)

        self.results.append({
            'Barragem': name,
            'Modelo': 'KG-LSTM (literatura)',
            'Best_Params': 'units=128, batch=4, Adam, MSE',
            **metrics
        })

        self._update_tracker(name, 'KG-LSTM (literatura)', y_test_real, preds_test, metrics)

    def run_nst_literature(self, name):
        print(f"⚙️ [NST (lit)] {name}...")

        train, val, test = self.dh.get_splits(name)

        lags = 6

        Xt, yt, Xv, yv, sx, sy = self._prepare_xy(train, val, lags)

        Xt = Xt.reshape(Xt.shape[0], lags, 1)
        Xv = Xv.reshape(Xv.shape[0], lags, 1)

        model = SimplifiedNST(
            d_model=32,
            num_heads=4,
            num_layers=2,
            epochs=100,
            batch_size=16
        )

        model.fit(Xt, yt, Xv, yv)

        trainval = pd.concat([train, val])
        Xt_f, yt_f, X_test, y_test_scaled, _, _ = self._prepare_xy(
            trainval, test, lags, scaler_x=sx, scaler_y=sy
        )

        X_test = X_test.reshape(X_test.shape[0], lags, 1)

        preds_test = np.expm1(sy.inverse_transform(
            model.predict(X_test).reshape(-1,1)
        )).ravel()

        y_test_real = np.expm1(sy.inverse_transform(
            y_test_scaled.reshape(-1,1)
        )).ravel()

        metrics = Metrics.calculate_all(y_test_real, preds_test)

        self.results.append({
            'Barragem': name,
            'Modelo': 'NST (literatura)',
            'Best_Params': 'd_model=32, heads=4, layers=2',
            **metrics
        })

        self._update_tracker(name, 'NST (literatura)', y_test_real, preds_test, metrics)

    def run_eklt_literature(self, name):
        print(f"⚙️ [EKLT (literatura)] {name}...")

        train, val, test = self.dh.get_splits(name)

        full_series_raw = pd.concat([train, val, test]).values.astype(np.float32)

        # Normalização (log1p + StandardScaler), no mesmo padrão dos demais modelos
        full_series_log = np.log1p(full_series_raw)
        scaler = StandardScaler()
        full_series_scaled = scaler.fit_transform(
            full_series_log.reshape(-1, 1)
        ).ravel().astype(np.float32)

        X = full_series_scaled.reshape(-1, 1)
        y = full_series_scaled

        T = 6
        P = 1
        enc = 64
        dec = 64

        model = EKLT(
            X=X,
            y=y,
            T=T,
            P=P,
            encoder_num_hidden=enc,
            decoder_num_hidden=dec,
            batch_size=32,
            learning_rate=0.001,
            epochs=50
        )

        model.train()

        preds_all_scaled = model.test(on_train=False)
        preds_all = np.expm1(
            scaler.inverse_transform(preds_all_scaled.reshape(-1, 1)).ravel()
        )

        test_len = len(test)
        preds_test = preds_all[-test_len:]

        y_test_true = test.values[-len(preds_test):]

        metrics = Metrics.calculate_all(y_test_true, preds_test)

        self.results.append({
            'Barragem': name,
            'Modelo': 'EKLT (literatura)',
            'Best_Params': 'T=6, enc=64, dec=64, lr=1e-3, batch=32',
            **metrics
        })

        self._update_tracker(name, 'EKLT (literatura)', y_test_true, preds_test, metrics)

    # ==============================================================================
    # 5.2 RESULTADOS E VISUALIZAÇÃO
    # ==============================================================================

    def get_results_df(self):
        return pd.DataFrame(self.results)

    def export_to_excel(self, filename="MSE_MAPE_Modelos_2025_Final.xlsx"):
        print(f"💾 Salvando {filename}..."); df_res = self.get_results_df()
        list_dfs = []
        if self.best_predictions:
            first = list(self.best_predictions.keys())[0]; _, _, test_ex = self.dh.get_splits(first); dates_ex = test_ex.index
            for name, data in self.best_predictions.items():
                dates = dates_ex[-len(data['y_true']):]
                temp_df = pd.DataFrame({f"{name}_Real": data['y_true'], f"{name}_Pred_{data['model']}": data['y_pred']}, index=dates)
                list_dfs.append(temp_df)
            final_preds_df = pd.concat(list_dfs, axis=1) if list_dfs else pd.DataFrame()
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            df_res.to_excel(writer, sheet_name='Metricas', index=False)
            if list_dfs: final_preds_df.to_excel(writer, sheet_name='Previsoes_Series')
        print("✅ Exportação concluída!")

class ResultsVisualizer:
    def __init__(self, engine, data_handler):
        self.engine = engine
        self.dh = data_handler

    def plot_comparison_per_dam(self):
        print("\nGRÁFICOS COMPARATIVOS INDIVIDUAIS (Esq: MSE | Dir: MAPE)")

        sorted_dams = sorted(list(self.engine.best_predictions.keys()))

        for name in sorted_dams:
            d_mape = self.engine.best_predictions.get(name)
            d_mse = self.engine.best_predictions_mse.get(name)

            if not d_mape or not d_mse: continue

            fig, ax = plt.subplots(1, 2, figsize=(18, 6))

            _, _, test = self.dh.get_splits(name)

            dates_mse = test.index[-len(d_mse['y_true']):]
            ax[0].plot(dates_mse, d_mse['y_true'], 'k-', alpha=0.6, label='Real')
            ax[0].plot(dates_mse, d_mse['y_pred'], 'b--', linewidth=2, label=f"{d_mse['model']}")
            ax[0].set_title(f"BARRAGEM: {name}\nMelhor MSE: {d_mse['model']} (MSE: {d_mse['mse']:.2e})", fontsize=11, fontweight='bold')
            ax[0].legend()
            ax[0].grid(True, linestyle=':', alpha=0.6)
            ax[0].set_ylabel('Volume')

            dates_mape = test.index[-len(d_mape['y_true']):]
            ax[1].plot(dates_mape, d_mape['y_true'], 'k-', alpha=0.6, label='Real')
            ax[1].plot(dates_mape, d_mape['y_pred'], 'r--', linewidth=2, label=f"{d_mape['model']}")
            ax[1].set_title(f"BARRAGEM: {name}\nMelhor MAPE: {d_mape['model']} (MAPE: {d_mape['mape']:.2f}%)", fontsize=11, fontweight='bold')
            ax[1].legend()
            ax[1].grid(True, linestyle=':', alpha=0.6)

            plt.tight_layout()
            plt.show()
            print("-" * 100)
