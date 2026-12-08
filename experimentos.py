"""Experimentos reproduzíveis: regressão e classificação multiclasse."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_diabetes, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay)

SEED = 42
tf.keras.utils.set_random_seed(SEED)
try:
    tf.config.experimental.enable_op_determinism()
except (AttributeError, RuntimeError):
    pass
OUT = Path('resultados')
OUT.mkdir(exist_ok=True)

def preparar(X, y, classificar=False):
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y if classificar else None)
    X_treino, X_val, y_treino, y_val = train_test_split(
        X_treino, y_treino, test_size=0.25, random_state=SEED,
        stratify=y_treino if classificar else None)
    escala = StandardScaler().fit(X_treino)
    return (escala.transform(X_treino), escala.transform(X_val),
            escala.transform(X_teste), y_treino, y_val, y_teste)

def grafico_perda(historico, caminho):
    plt.figure(figsize=(7, 4))
    plt.plot(historico.history['loss'], label='Treino')
    plt.plot(historico.history['val_loss'], label='Validação')
    plt.xlabel('Época'); plt.ylabel('Função de perda'); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / caminho, dpi=150); plt.close()

def parada():
    return tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=30,
                                             restore_best_weights=True)

def regressao():
    dados = load_diabetes()
    X, V, T, y, yv, yt = preparar(dados.data, dados.target)
    # Escala do alvo ajustada somente no treino e revertida antes das métricas.
    sy = StandardScaler().fit(y.reshape(-1, 1))
    ys = sy.transform(y.reshape(-1, 1)).ravel()
    yvs = sy.transform(yv.reshape(-1, 1)).ravel()
    modelo = tf.keras.Sequential([
        tf.keras.Input(shape=(X.shape[1],)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1)])
    modelo.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='mse')
    hist = modelo.fit(X, ys, validation_data=(V, yvs), epochs=500, batch_size=16,
                      callbacks=[parada()], verbose=0)
    pred = sy.inverse_transform(modelo.predict(T, verbose=0)).ravel()
    base = LinearRegression().fit(X, y).predict(T)
    def metricas(p):
        return {'MAE': float(mean_absolute_error(yt, p)),
                'RMSE': float(np.sqrt(mean_squared_error(yt, p))),
                'R2': float(r2_score(yt, p))}
    grafico_perda(hist, 'perda_regressao.png')
    plt.figure(figsize=(6, 5)); plt.scatter(yt, pred, alpha=.7)
    limites = [min(yt.min(), pred.min()), max(yt.max(), pred.max())]
    plt.plot(limites, limites, 'r--'); plt.xlabel('Valor real'); plt.ylabel('Valor previsto')
    plt.tight_layout(); plt.savefig(OUT / 'regressao_real_previsto.png', dpi=150); plt.close()
    return {'amostras': {'treino':len(y),'validacao':len(yv),'teste':len(yt)},
            'epocas': len(hist.history['loss']), 'rede_neural':metricas(pred),
            'regressao_linear':metricas(base)}

def classificacao():
    dados = load_wine()
    X, V, T, y, yv, yt = preparar(dados.data, dados.target, True)
    modelo = tf.keras.Sequential([
        tf.keras.Input(shape=(X.shape[1],)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(3, activation='softmax')])
    modelo.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                   loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    hist = modelo.fit(X, y, validation_data=(V, yv), epochs=300, batch_size=16,
                      callbacks=[parada()], verbose=0)
    pred = np.argmax(modelo.predict(T, verbose=0), axis=1)
    base = LogisticRegression(max_iter=2000, random_state=SEED).fit(X, y).predict(T)
    def metricas(p):
        return {'acuracia':float(accuracy_score(yt,p)),
                'f1_macro':float(f1_score(yt,p,average='macro',zero_division=0))}
    grafico_perda(hist, 'perda_classificacao.png')
    ConfusionMatrixDisplay(confusion_matrix(yt, pred), display_labels=dados.target_names).plot(cmap='Blues')
    plt.tight_layout(); plt.savefig(OUT / 'matriz_confusao.png', dpi=150); plt.close()
    return {'amostras': {'treino':len(y),'validacao':len(yv),'teste':len(yt)},
            'epocas':len(hist.history['loss']), 'rede_neural':metricas(pred),
            'regressao_logistica':metricas(base),
            'matriz_confusao':confusion_matrix(yt,pred).tolist()}

if __name__ == '__main__':
    resultados = {'regressao_diabetes': regressao(), 'classificacao_wine': classificacao(),
                  'configuracao': {'semente':SEED,'tensorflow':tf.__version__,
                                  'divisao':'60% treino, 20% validação, 20% teste, com arredondamentos'}}
    (OUT / 'metricas.json').write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(resultados, indent=2, ensure_ascii=False))
