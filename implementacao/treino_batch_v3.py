"""
TREINO EM LOTE do modelo de recomendação de coberturas  (v3)
============================================================

Documento de referência: pipeline_c2ucb_seguro_didatico_v5.md

O QUE ESTE SCRIPT FAZ, EM ORDEM
-------------------------------
  1. Valida o histórico recebido (colunas, valores de y, nulos).
  2. Separa o histórico em duas fatias que NUNCA se misturam:
       - fatia do TREINO de theta   (todas as opcionais, exceto a reserva)
       - fatia do BASELINE          (rodadas aleatórias reservadas, Etapa 4)
  3. Monta X, onde cada linha é x(i) = [ c , f_i , c ⊗ f_i ]      (Etapa 3)
  4. Ajusta theta com sklearn.linear_model.LogisticRegression      (Etapa 9)
  5. Calcula H_theta (matriz d x d) com o piso de curvatura nu     (Etapa 9)
  6. Calcula o baseline b_i de cada cobertura opcional             (Etapa 4)
  7. Roda diagnósticos (convergência, eventos por coluna, duplicatas)
  8. Salva tudo num pickle, que é o único insumo da escoragem.

COMO CADA OBJETO SE RELACIONA COM O PIPELINE
--------------------------------------------
  theta      vetor (d,)    -> a "régua" compartilhada entre as 10 opcionais
  H_theta    matriz (d,d)  -> UMA só para o modelo; mede o quanto já se
                              aprendeu sobre cada coluna de x
  b_i        escalar       -> UM por cobertura opcional (taxa de referência)
  Var[logit(b_i)] escalar  -> UM por cobertura opcional

  (A variância de eta(i), que é UM NÚMERO por par cliente-cobertura, é
   calculada na escoragem: Var[eta] = x' H^-1 x. Ver escoragem_lote_v3.py.)

PRESSUPOSTOS
------------
  * As variáveis de cliente e de cobertura já chegam TRATADAS (dummies e
    numéricas prontas), vindas de uma feature store. Os cortes de
    discretização são fixos e versionados -- este script não recalcula nada.
  * Coberturas obrigatórias NUNCA entram no treino (y é sempre 1).
  * O histórico tem uma linha por observação (cliente x cobertura x rodada).
    "Não ofertada e não adicionada" não gera linha (Etapa 8).

NÃO HÁ PARÂMETRO P. O único parâmetro de negócio da decisão é R (razão de
chances mínima), que é usado na ESCORAGEM, não aqui.
"""

import pickle
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


# ===========================================================================
# PASSO 1 -- Validação do histórico
# ===========================================================================

def validar_historico(df, colunas_cliente, colunas_cobertura,
                      coluna_cobertura_id, coluna_y, coluna_origem):
    """
    Confere se o histórico tem o formato esperado, ANTES de qualquer cálculo.
    Falha cedo, com uma mensagem clara, em vez de produzir um modelo errado.

    Verificações:
      - todas as colunas necessárias existem;
      - y só contém 0 e 1;
      - não há valores nulos nas colunas que viram X.

    Parâmetros
    ----------
    df : pd.DataFrame
        Histórico completo.
    colunas_cliente, colunas_cobertura : list[str]
        Colunas que formam c e f_i.
    coluna_cobertura_id, coluna_y, coluna_origem : str
        Nomes das colunas de id da cobertura, resultado e origem da rodada.

    Retorna
    -------
    None. Levanta ValueError se algo estiver errado.
    """
    obrigatorias = (list(colunas_cliente) + list(colunas_cobertura)
                    + [coluna_cobertura_id, coluna_y, coluna_origem])
    faltando = [c for c in obrigatorias if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes no histórico: {faltando}")

    if not set(df[coluna_y].dropna().unique()).issubset({0, 1}):
        raise ValueError(f"A coluna '{coluna_y}' deve conter apenas 0 e 1.")
    if df[coluna_y].isna().any():
        raise ValueError(f"A coluna '{coluna_y}' tem valores nulos.")

    colunas_x = list(colunas_cliente) + list(colunas_cobertura)
    nulos = df[colunas_x].isna().sum()
    nulos = nulos[nulos > 0]
    if len(nulos) > 0:
        raise ValueError(f"Valores nulos em colunas de x: {nulos.to_dict()}")


# ===========================================================================
# PASSO 2 -- Separação das duas fatias do histórico
# ===========================================================================

def separar_treino_e_baseline(df, coberturas_obrigatorias, coluna_cobertura_id,
                              coluna_origem, valor_origem_reservada_baseline):
    """
    Separa o histórico em:

      df_treino    -> alimenta o ajuste de theta e de H_theta.
                      Exclui (a) obrigatórias, que nunca variam, e (b) a
                      fatia reservada para o baseline.

      df_baseline  -> alimenta APENAS o cálculo do baseline b_i.
                      (Ainda será filtrada em calcular_baseline_por_cobertura
                      para contar só ofertas genuinamente sorteadas.)

    Por que separar: se as mesmas observações alimentassem theta e o
    baseline, os dois deixariam de ser independentes e a soma de variâncias
    da Etapa 5 ficaria inválida.

    A regra da separação tem que depender só de algo definido ANTES de
    conhecer y (aqui, a coluna `coluna_origem`, gravada no momento da rodada).

    Retorna
    -------
    (pd.DataFrame, pd.DataFrame)
        df_treino, df_baseline
    """
    eh_obrigatoria = df[coluna_cobertura_id].isin(coberturas_obrigatorias)
    eh_reserva = df[coluna_origem] == valor_origem_reservada_baseline

    df_treino = df[~eh_obrigatoria & ~eh_reserva].reset_index(drop=True)
    df_baseline = df[~eh_obrigatoria & eh_reserva].reset_index(drop=True)
    return df_treino, df_baseline


# ===========================================================================
# PASSO 3 -- Montagem de x(i) = [ c , f_i , c ⊗ f_i ]
# ===========================================================================

def montar_x_lote(df, colunas_cliente, colunas_cobertura):
    """
    Monta a matriz X (uma linha por observação), onde cada linha é

        x(i) = concat( c , f_i , c ⊗ f_i )

    - c        : perfil do cliente (já tratado)
    - f_i      : atributos da cobertura (já tratados)
    - c ⊗ f_i  : interação (produto de cada coluna de c por cada coluna de
                 f_i) -- permite aprender relações cruzadas, como "clientes
                 de renda alta valorizam coberturas de determinada categoria"

    Esta é a ÚNICA construção feita aqui; a codificação categórica é da
    feature store. A ordem das colunas é sempre [c, f_i, c⊗f_i], e a mesma
    ordem é usada na escoragem.

    Parâmetros
    ----------
    df : pd.DataFrame
        Uma linha por observação.
    colunas_cliente, colunas_cobertura : list[str]
        Nomes das colunas de c e de f_i.

    Retorna
    -------
    np.ndarray de forma (N, d), com
        d = dim(c) + dim(f) + dim(c) * dim(f)
    """
    C = df[colunas_cliente].to_numpy(dtype=float)     # (N, dim_c)
    F = df[colunas_cobertura].to_numpy(dtype=float)   # (N, dim_f)
    # produto externo linha a linha, achatado -- vetorizado por broadcasting
    interacao = (C[:, :, None] * F[:, None, :]).reshape(len(df), -1)
    return np.concatenate([C, F, interacao], axis=1)


def nomes_das_colunas_de_x(colunas_cliente, colunas_cobertura):
    """
    Devolve o nome de cada coluna de X, na mesma ordem de montar_x_lote.
    Útil para inspecionar theta ("qual coeficiente é de qual variável?").

    Retorna
    -------
    list[str] com d nomes, ex.: ["idade_norm", ..., "risco_ambiental", ...,
    "idade_norm x risco_ambiental", ...]
    """
    interacoes = [f"{c} x {f}" for c in colunas_cliente for f in colunas_cobertura]
    return list(colunas_cliente) + list(colunas_cobertura) + interacoes


# ===========================================================================
# PASSO 4 -- Ajuste de theta com a regressão logística do sklearn
# ===========================================================================

def ajustar_theta_sklearn(X, y, lam):
    """
    Ajusta theta com sklearn.linear_model.LogisticRegression.

    Correspondência com o MAP do pipeline (Etapa 9):
        sklearn minimiza   (1/2)||theta||^2 + C * (-log verossimilhança)
        o MAP minimiza     (lam/2)||theta||^2 + (-log verossimilhança)
    As duas têm o mesmo ponto ótimo quando  C = 1 / lam.

    fit_intercept=False: x(i) não tem intercepto separado. Se quiserem um,
    inclua uma coluna constante (= 1) em colunas_cliente.

    Parâmetros
    ----------
    X : np.ndarray (N, d)
    y : np.ndarray (N,), valores 0/1
    lam : float > 0
        Regularização. Valores de partida: entre 0,5 e 2,0.

    Retorna
    -------
    (LogisticRegression, np.ndarray)
        O modelo ajustado (usado na escoragem via decision_function e
        predict_proba) e theta_hat (d,).
    """
    # tol baixo de propósito: o critério de parada do sklearn é medido por
    # observação, então o padrão (1e-4) para cedo demais com N grande e deixa
    # H_theta calculada num theta ligeiramente fora do ótimo.
    modelo = LogisticRegression(C=1.0 / lam, fit_intercept=False,
                                solver="lbfgs", max_iter=5000, tol=1e-10)
    modelo.fit(X, y)
    return modelo, modelo.coef_.flatten()


def sigmoide(z):
    """sigma(z) = 1 / (1 + exp(-z)), numericamente estável. Aceita array."""
    return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))


def verificar_convergencia(theta_hat, X, y, lam):
    """
    Confere se o sklearn realmente chegou ao ponto ótimo do MAP.

    No ótimo, o gradiente da log-posteriori é zero:
        grad = X' (y - p) - lam * theta   ≈  0

    Se a norma do gradiente for grande, ou o otimizador não convergiu, ou
    C != 1/lam. É uma checagem barata que prova a equivalência sklearn <-> MAP.

    Retorna
    -------
    float : norma do gradiente (esperado: próximo de zero, ex.: abaixo de 1e-3).
    """
    p = sigmoide(X @ theta_hat)
    grad = X.T @ (y - p) - lam * theta_hat
    return float(np.linalg.norm(grad))


# ===========================================================================
# PASSO 5 -- H_theta: a matriz de incerteza sobre theta
# ===========================================================================

def calcular_H_theta(theta_hat, X, lam, tau):
    """
    Calcula H_theta (aproximação de Laplace), uma matriz (d, d):

        H_theta = lam * I  +  soma_n  max( p_n (1 - p_n) , tau ) * x_n x_n'

    Intuição:
      - cada observação soma uma "porção de informação" na direção do seu
        próprio x_n  (x_n x_n' é uma matriz d x d de posto 1);
      - o peso p_n(1-p_n) é grande quando o modelo está incerto (p perto de
        0,5) e pequeno quando está quase certo;
      - o piso tau impede o peso de zerar em casos "óbvios" (efeito kappa,
        Etapa 9) -- por isso é MULTIPLICADO por x_n x_n', nunca somado como
        tau * I, que vazaria confiança para direções sem dados;
      - lam * I é a contribuição da priori.

    H_theta tem UM único exemplar para o modelo inteiro. Quanto MAIOR a
    informação numa direção, MENOR a variância nela (H^-1).

    Parâmetros
    ----------
    theta_hat : np.ndarray (d,)
    X : np.ndarray (N, d) -- a MESMA matriz usada no ajuste.
    lam : float -- o mesmo lambda do ajuste.
    tau : float -- piso de curvatura (partida: 0,02 a 0,10).

    Retorna
    -------
    np.ndarray (d, d)
    """
    d = X.shape[1]
    p = sigmoide(X @ theta_hat)
    pesos = np.maximum(p * (1 - p), tau)               # (N,)
    return lam * np.eye(d) + X.T @ (X * pesos[:, None])


# ===========================================================================
# PASSO 6 -- Baseline b_i de cada cobertura opcional
# ===========================================================================

def calcular_baseline_por_cobertura(df_baseline, coberturas_opcionais,
                                    coluna_cobertura_id, coluna_y,
                                    coluna_ofertada_aleatoriamente=None):
    """
    Calcula, para cada cobertura opcional, a taxa de aceitação b_i observada
    SÓ na fatia reservada (a mesma que nunca treina theta), e sua incerteza.

    Fórmulas (Etapa 4):
        b_i            = aceitações / n_i
        logit(b_i)     = ln( b_i / (1 - b_i) )
        Var[logit(b_i)] ≈ 1 / ( n_i * b_i * (1 - b_i) )      (método delta)

    Cada uma é UM NÚMERO por cobertura (igual para todos os clientes, pois
    b_i é uma taxa da população).

    Só contam observações em que a cobertura foi genuinamente sorteada na
    oferta aleatória. Adições espontâneas do cliente NÃO entram (elas são
    escolha do cliente, não exposição exógena), embora continuem alimentando
    o treino de theta.

    Parâmetros
    ----------
    df_baseline : pd.DataFrame
        Saída (segunda) de separar_treino_e_baseline.
    coberturas_opcionais : list
    coluna_cobertura_id, coluna_y : str
    coluna_ofertada_aleatoriamente : str ou None
        Coluna booleana: True = sorteada na oferta aleatória; False =
        adição espontânea. Se None, todas as linhas contam.

    Retorna
    -------
    dict  {cobertura_id: {"n", "b", "logit_b", "var_logit_b"}}
        Para n = 0 os demais campos são None, e a cobertura fica fora do
        teste de significância até acumular dado (período de aquecimento).
    """
    df = df_baseline
    if coluna_ofertada_aleatoriamente is not None:
        df = df[df[coluna_ofertada_aleatoriamente] == True]  # noqa: E712

    resultado = {}
    for cobertura_id in coberturas_opcionais:
        y_i = df.loc[df[coluna_cobertura_id] == cobertura_id, coluna_y]
        n = len(y_i)
        if n == 0:
            resultado[cobertura_id] = {"n": 0, "b": None, "logit_b": None, "var_logit_b": None}
            continue

        b = float(y_i.mean())
        b_seguro = min(max(b, 1e-4), 1 - 1e-4)          # evita b = 0 ou 1 exatos
        resultado[cobertura_id] = {
            "n": n,
            "b": b,
            "logit_b": float(np.log(b_seguro / (1 - b_seguro))),
            "var_logit_b": float(1 / (n * b_seguro * (1 - b_seguro))),
        }
    return resultado


# ===========================================================================
# PASSO 7 -- Diagnósticos
# ===========================================================================

def diagnosticar_eventos_por_coluna(y, d, minimo_recomendado=10):
    """
    Regra EPV (events per variable, Peduzzi 1996): a classe MINORITÁRIA deve
    ter ao menos 10 a 20 observações por coluna de x. Aqui d já conta cada
    dummy e cada interação como uma coluna.

    Parâmetros
    ----------
    y : np.ndarray (N,)
    d : int -- número de colunas de x.
    minimo_recomendado : int

    Retorna
    -------
    dict {"eventos_minoritarios", "d", "epv", "alerta": bool}
    """
    eventos = int(min(y.sum(), len(y) - y.sum()))
    epv = eventos / d
    return {"eventos_minoritarios": eventos, "d": d, "epv": epv,
            "alerta": epv < minimo_recomendado}


def checar_coberturas_com_atributos_duplicados(df, coberturas_opcionais,
                                               coluna_cobertura_id, colunas_cobertura):
    """
    Duas coberturas com exatamente o mesmo f_i são indistinguíveis para o
    modelo (theta não tem ID). Esta checagem lista os pares duplicados --
    deveria rodar também no cadastro do catálogo.

    Retorna
    -------
    list[tuple] com os pares de cobertura_id duplicados (vazia = tudo certo).
    """
    f = (df[df[coluna_cobertura_id].isin(coberturas_opcionais)]
         .drop_duplicates(coluna_cobertura_id)
         .set_index(coluna_cobertura_id)[colunas_cobertura])
    duplicadas = []
    ids = list(f.index)
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if np.allclose(f.loc[ids[a]].to_numpy(float), f.loc[ids[b]].to_numpy(float)):
                duplicadas.append((ids[a], ids[b]))
    return duplicadas


# ===========================================================================
# ORQUESTRAÇÃO -- treino completo
# ===========================================================================

def treinar_modelo_batch(
    df_interacoes,
    colunas_cliente,
    colunas_cobertura,
    coberturas_obrigatorias,
    coberturas_opcionais,
    coluna_cobertura_id="cobertura_id",
    coluna_y="y",
    coluna_origem="origem",
    valor_origem_reservada_baseline="aleatoria_reservada_baseline",
    coluna_ofertada_aleatoriamente="ofertada_aleatoriamente",
    lam=1.0,
    tau=0.05,
    z_critico=1.645,
    caminho_saida="modelo_coberturas.pkl",
):
    """
    Executa o treino completo (passos 1 a 8) e salva o pickle.

    Parâmetros
    ----------
    df_interacoes : pd.DataFrame
        Histórico completo, já tratado. Colunas esperadas: as de
        colunas_cliente, as de colunas_cobertura, coluna_cobertura_id,
        coluna_y, coluna_origem e (opcional) coluna_ofertada_aleatoriamente.
    colunas_cliente, colunas_cobertura : list[str]
        Colunas de c e de f_i.
    coberturas_obrigatorias, coberturas_opcionais : list
        Ids. As obrigatórias nunca entram no treino nem no baseline.
    coluna_cobertura_id, coluna_y, coluna_origem : str
        Nomes das colunas no schema real da feature store.
    valor_origem_reservada_baseline : str
        Valor de `coluna_origem` que marca as rodadas reservadas ao baseline.
    coluna_ofertada_aleatoriamente : str ou None
        Ver calcular_baseline_por_cobertura.
    lam : float
        Regularização lambda (theta e H_theta).
    tau : float
        Piso de curvatura.
    z_critico : float
        Valor crítico do teste (1,645 = 95% unilateral). Fica salvo no pickle
        para a escoragem usar o mesmo valor.
    caminho_saida : str
        Onde salvar o pickle.

    Retorna
    -------
    dict -- o mesmo conteúdo do pickle.
    """
    coberturas_obrigatorias = set(coberturas_obrigatorias)
    coberturas_opcionais = list(coberturas_opcionais)

    # 1. validar
    validar_historico(df_interacoes, colunas_cliente, colunas_cobertura,
                      coluna_cobertura_id, coluna_y, coluna_origem)

    # 2. separar treino x baseline
    df_treino, df_baseline = separar_treino_e_baseline(
        df_interacoes, coberturas_obrigatorias, coluna_cobertura_id,
        coluna_origem, valor_origem_reservada_baseline)

    # 3. montar X e y
    X = montar_x_lote(df_treino, colunas_cliente, colunas_cobertura)
    y = df_treino[coluna_y].to_numpy(dtype=float)

    # 4. theta
    modelo_sklearn, theta_hat = ajustar_theta_sklearn(X, y, lam)

    # 5. H_theta
    H_theta = calcular_H_theta(theta_hat, X, lam, tau)

    # 6. baseline
    baseline_por_cobertura = calcular_baseline_por_cobertura(
        df_baseline, coberturas_opcionais, coluna_cobertura_id, coluna_y,
        coluna_ofertada_aleatoriamente)

    # 7. diagnósticos
    norma_grad = verificar_convergencia(theta_hat, X, y, lam)
    epv = diagnosticar_eventos_por_coluna(y, X.shape[1])
    duplicadas = checar_coberturas_com_atributos_duplicados(
        df_interacoes, coberturas_opcionais, coluna_cobertura_id, colunas_cobertura)

    # 8. salvar
    modelo = {
        "modelo_sklearn": modelo_sklearn,
        "theta_hat": theta_hat,
        "H_theta": H_theta,
        "nomes_colunas_x": nomes_das_colunas_de_x(colunas_cliente, colunas_cobertura),
        "colunas_cliente": list(colunas_cliente),
        "colunas_cobertura": list(colunas_cobertura),
        "coberturas_obrigatorias": coberturas_obrigatorias,
        "coberturas_opcionais": coberturas_opcionais,
        "baseline_por_cobertura": baseline_por_cobertura,
        "lam": lam,
        "tau": tau,
        "z_critico": z_critico,
        "n_observacoes_treino": len(y),
        "diagnosticos": {"norma_gradiente": norma_grad, "epv": epv,
                         "coberturas_duplicadas": duplicadas},
        "data_treino": datetime.now().isoformat(),
    }
    with open(caminho_saida, "wb") as f:
        pickle.dump(modelo, f)

    _imprimir_relatorio(modelo, len(df_baseline), caminho_saida)
    return modelo


def _imprimir_relatorio(modelo, n_baseline, caminho_saida):
    """Imprime um resumo legível do treino."""
    diag = modelo["diagnosticos"]
    d = modelo["H_theta"].shape[0]
    print("=" * 66)
    print(f"Modelo salvo em: {caminho_saida}")
    print(f"  observações no treino de theta : {modelo['n_observacoes_treino']}")
    print(f"  observações reservadas (baseline): {n_baseline}")
    print(f"  dimensão d de x(i)             : {d}   (H_theta é {d}x{d})")
    print(f"  norma do gradiente no ótimo    : {diag['norma_gradiente']:.2e}  (esperado ~0)")
    e = diag["epv"]
    print(f"  eventos minoritários por coluna: {e['epv']:.1f}  "
          f"({'ALERTA: abaixo de 10' if e['alerta'] else 'ok'})")
    if diag["coberturas_duplicadas"]:
        print(f"  ATENÇÃO -- coberturas com f_i idêntico: {diag['coberturas_duplicadas']}")
    print("  baseline por cobertura opcional:")
    for cid, info in modelo["baseline_por_cobertura"].items():
        if info["n"] == 0:
            print(f"    {cid:28s} n=0     (ainda sem baseline -> fora do teste)")
        else:
            print(f"    {cid:28s} n={info['n']:<5d} b={info['b']:.3f}  "
                  f"Var[logit b]={info['var_logit_b']:.3f}")
    print("=" * 66)


if __name__ == "__main__":
    df_interacoes = pd.read_parquet("historico_interacoes_tratado.parquet")

    colunas_cliente = ["idade_norm", "renda_norm"]
    colunas_cobertura = [
        "risco_ambiental", "risco_seguranca", "risco_estrutural",
        "preco_barato", "preco_medio", "preco_caro", "freq_sinistro_norm",
    ]
    coberturas_obrigatorias = ["Incendio", "Responsabilidade_Civil", "Queda_de_Raio", "Desmoronamento"]
    coberturas_opcionais = [
        "Desastres_Naturais", "Danos_Eletricos", "Roubo_Furto", "Conteudo_Residencial",
        "Vidros", "Vendaval", "Curto_Circuito", "Assistencia_Encanador",
        "Assistencia_Chaveiro", "Equipamentos_Eletronicos",
    ]

    treinar_modelo_batch(
        df_interacoes=df_interacoes,
        colunas_cliente=colunas_cliente,
        colunas_cobertura=colunas_cobertura,
        coberturas_obrigatorias=coberturas_obrigatorias,
        coberturas_opcionais=coberturas_opcionais,
        lam=1.0,
        tau=0.05,
        caminho_saida="modelo_coberturas.pkl",
    )
