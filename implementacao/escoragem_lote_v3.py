"""
ESCORAGEM EM LOTE do modelo de recomendação de coberturas  (v3)
===============================================================

Documento de referência: pipeline_c2ucb_seguro_didatico_v5.md

Entrada: um DataFrame com UMA LINHA POR PAR (cliente, cobertura), já tratado
(mesmo formato do treino). Saída: o mesmo DataFrame com as colunas da decisão
e, por fim, o pacote de cada cliente.

O QUE ACONTECE COM CADA LINHA
-----------------------------
  Obrigatória -> entra sempre, sem nenhum cálculo.
  Opcional    -> passa pelas Etapas 3 a 5:

    Etapa 3   eta(i)      = theta' x(i)             log-odds do par
              Var[eta(i)] = x(i)' H^-1 x(i)         incerteza desse log-odds
    Etapa 4   logit(b_i), Var[logit(b_i)]           referência da cobertura
    Etapa 5   D(i)        = eta(i) - logit(b_i)     log da razão de chances
              Var[D(i)]   = Var[eta] + Var[logit b]
              folga       = D - z * sqrt(Var[D]) - ln(R)
              entra no pacote  <=>  folga > 0

FORMATO DE CADA QUANTIDADE (a dúvida mais comum)
------------------------------------------------
  x(i)           vetor (d,)      um por linha do lote
  H_theta        matriz (d, d)   UMA para o modelo todo (vem do pickle)
  Var[eta(i)]    ESCALAR         um por linha: x' H^-1 x colapsa em 1 número
  Var[logit b_i] ESCALAR         um por cobertura (igual p/ todos os clientes)
  Var[D(i)]      ESCALAR         um por linha

  Ou seja: o mesmo cliente tem 10 variâncias, uma por cobertura opcional.
  Não é a variabilidade do resultado (aceitar/recusar), é a incerteza do
  MODELO sobre o log-odds daquele par.

PARÂMETRO DE NEGÓCIO: R (razão de chances mínima)
-------------------------------------------------
  R > 1  exige vantagem clara sobre a referência (pacotes enxutos).
  R = 1  exige só significância estatística.
  R < 1  (ex.: 0,7) aprova desde que haja confiança de que o cliente NÃO é
         muito pior que a referência. Racional: recusar antes de o cliente
         ver não gera observação e o modelo nunca aprende com o erro; ofertar
         e ser recusado gera uma observação que ensina o modelo.
  Pode ser um número único ou um dict {cobertura_id: R}.

  NÃO HÁ PARÂMETRO P (piso absoluto): foi removido do desenho.
"""

import pickle

import numpy as np
import pandas as pd

from treino_batch_v3 import montar_x_lote, sigmoide


# ===========================================================================
# Carregamento
# ===========================================================================

def carregar_modelo(caminho_pickle):
    """
    Carrega o pickle gerado por treino_batch_v3.treinar_modelo_batch.

    Retorna
    -------
    dict com: modelo_sklearn, theta_hat, H_theta, colunas_cliente,
    colunas_cobertura, coberturas_obrigatorias, coberturas_opcionais,
    baseline_por_cobertura, z_critico, ...
    """
    with open(caminho_pickle, "rb") as f:
        return pickle.load(f)


# ===========================================================================
# Etapa 3 -- eta(i) e Var[eta(i)], para todas as linhas de uma vez
# ===========================================================================

def calcular_eta_e_variancia_lote(df, colunas_cliente, colunas_cobertura,
                                  modelo_sklearn, H_theta):
    """
    Para cada linha (par cliente-cobertura) calcula:

        eta(i)       = theta' x(i)                 (log-odds)
        p_estimado   = sigma(eta(i))               (probabilidade)
        Var[eta(i)]  = x(i)' H_theta^-1 x(i)       (UM número por linha)

    A variância vem de uma propriedade padrão: se theta ~ N(theta_hat, H^-1),
    a variância da combinação linear a'theta é a' H^-1 a. Aqui a = x(i).

    Eficiência: H_theta é a mesma para todas as linhas, então é invertida
    UMA vez; o produto x' H^-1 x de todas as linhas sai de um único einsum.

    Parâmetros
    ----------
    df : pd.DataFrame com as colunas de cliente e de cobertura.
    colunas_cliente, colunas_cobertura : list[str] -- as MESMAS do treino.
    modelo_sklearn : LogisticRegression ajustado.
    H_theta : np.ndarray (d, d).

    Retorna
    -------
    (eta, variancia_eta, p_estimado) -- três arrays (N,), mesma ordem de df.
    """
    X = montar_x_lote(df, colunas_cliente, colunas_cobertura)      # (N, d)

    eta = modelo_sklearn.decision_function(X)                      # (N,)
    p_estimado = modelo_sklearn.predict_proba(X)[:, 1]             # (N,)

    H_inv = np.linalg.inv(H_theta)                                 # (d, d)
    variancia_eta = np.einsum("nj,jk,nk->n", X, H_inv, X)          # (N,)
    return eta, variancia_eta, p_estimado


# ===========================================================================
# Etapas 4 e 5 -- teste de significância contra ln(R)
# ===========================================================================

def _valor_por_cobertura(parametro, cobertura_ids, padrao):
    """
    Aceita um número único OU um dict {cobertura_id: valor} e devolve um
    array (N,) com o valor correspondente a cada linha.
    """
    if isinstance(parametro, dict):
        return np.array([parametro.get(c, padrao) for c in cobertura_ids], dtype=float)
    return np.full(len(cobertura_ids), float(parametro))


def testar_significancia_lote(cobertura_ids, eta, variancia_eta,
                              baseline_por_cobertura, z_critico,
                              razao_de_chances_minima=1.0):
    """
    Etapa 5: testa H0: OR(i) <= R  contra  H1: OR(i) > R, linha a linha.

        D(i)      = eta(i) - logit(b_i)
        Var[D(i)] = Var[eta(i)] + Var[logit(b_i)]
        folga     = D - z * sqrt(Var[D]) - ln(R)
        passa     <=>  folga > 0

    Também calcula a probabilidade mínima que a estimativa pontual precisaria
    ter para passar, com o teste de hipótese incluído:

        p_minima = sigma( logit(b) + ln(R) + z * sqrt(Var[D]) )

    (passa  <=>  p_estimado > p_minima; é a mesma regra, em escala de
    probabilidade, e é a coluna mais fácil de explicar ao negócio.)

    Coberturas sem baseline (n = 0) não podem ser testadas: ficam
    reprovadas até acumularem dado (período de aquecimento).

    Parâmetros
    ----------
    cobertura_ids : array-like (N,)
    eta, variancia_eta : np.ndarray (N,) -- saída de calcular_eta_e_variancia_lote.
    baseline_por_cobertura : dict -- modelo["baseline_por_cobertura"].
    z_critico : float -- ex.: 1,645.
    razao_de_chances_minima : float ou dict -- R. Pode ser < 1.

    Retorna
    -------
    dict de arrays (N,):
        baseline, n_baseline, d, variancia_d, folga_teste, p_minima_exigida,
        passa_no_teste, tem_baseline
    """
    cobertura_ids = np.asarray(cobertura_ids)
    n = len(cobertura_ids)

    logit_b = np.full(n, np.nan)
    var_logit_b = np.full(n, np.nan)
    baseline = np.full(n, np.nan)
    n_baseline = np.zeros(n, dtype=int)
    for idx, cid in enumerate(cobertura_ids):
        info = baseline_por_cobertura.get(cid)
        if info is not None and info["n"] > 0:
            logit_b[idx] = info["logit_b"]
            var_logit_b[idx] = info["var_logit_b"]
            baseline[idx] = info["b"]
            n_baseline[idx] = info["n"]
    tem_baseline = n_baseline > 0

    ln_R = np.log(_valor_por_cobertura(razao_de_chances_minima, cobertura_ids, 1.0))

    d = eta - logit_b
    variancia_d = variancia_eta + var_logit_b
    margem_incerteza = z_critico * np.sqrt(variancia_d)

    folga_teste = d - margem_incerteza - ln_R
    p_minima_exigida = sigmoide(logit_b + ln_R + margem_incerteza)
    passa_no_teste = tem_baseline & (folga_teste > 0)

    return {
        "baseline": baseline, "n_baseline": n_baseline,
        "d": d, "variancia_d": variancia_d,
        "folga_teste": folga_teste, "p_minima_exigida": p_minima_exigida,
        "passa_no_teste": passa_no_teste, "tem_baseline": tem_baseline,
    }


# ===========================================================================
# Escoragem completa
# ===========================================================================

def escorar_lote(df_scoring, modelo, coluna_cobertura_id="cobertura_id",
                 razao_de_chances_minima=1.0):
    """
    Escora um lote inteiro (cliente x cobertura) e decide o que entra no pacote.

    Parâmetros
    ----------
    df_scoring : pd.DataFrame
        Uma linha por (cliente, cobertura), com as colunas de
        modelo["colunas_cliente"] + modelo["colunas_cobertura"] e
        coluna_cobertura_id. Pode conter obrigatórias e opcionais.
        Se houver regra de elegibilidade, filtre as linhas inelegíveis ANTES
        de chamar esta função (elegibilidade é regra de negócio, não do modelo).
    modelo : dict -- saída de carregar_modelo.
    coluna_cobertura_id : str
    razao_de_chances_minima : float ou dict
        R. Sugestão de teste: 0,7. Ver o docstring do módulo.

    Retorna
    -------
    pd.DataFrame -- cópia de df_scoring com as colunas:
        eta              log-odds estimado do par
        variancia_eta    incerteza do log-odds (escalar por linha)
        p_estimado       sigma(eta)
        baseline, n_baseline
        d, variancia_d   log da razão de chances e sua variância
        folga_teste      > 0 aprova
        p_minima_exigida probabilidade mínima para passar (com teste de hipótese)
        entra_no_pacote  decisão final
        motivo           texto curto explicando a decisão
    """
    df = df_scoring.reset_index(drop=True).copy()

    for coluna in ["eta", "variancia_eta", "p_estimado", "baseline",
                   "d", "variancia_d", "folga_teste", "p_minima_exigida"]:
        df[coluna] = np.nan
    df["n_baseline"] = 0
    df["entra_no_pacote"] = False
    df["motivo"] = ""

    eh_obrigatoria = df[coluna_cobertura_id].isin(modelo["coberturas_obrigatorias"])
    df.loc[eh_obrigatoria, "entra_no_pacote"] = True
    df.loc[eh_obrigatoria, "motivo"] = "obrigatória -- sempre incluída"

    idx = df.index[~eh_obrigatoria]
    if len(idx) == 0:
        return df
    opcionais = df.loc[idx]

    eta, variancia_eta, p_estimado = calcular_eta_e_variancia_lote(
        opcionais, modelo["colunas_cliente"], modelo["colunas_cobertura"],
        modelo["modelo_sklearn"], modelo["H_theta"])

    r = testar_significancia_lote(
        opcionais[coluna_cobertura_id].to_numpy(), eta, variancia_eta,
        modelo["baseline_por_cobertura"], modelo["z_critico"],
        razao_de_chances_minima=razao_de_chances_minima)

    df.loc[idx, "eta"] = eta
    df.loc[idx, "variancia_eta"] = variancia_eta
    df.loc[idx, "p_estimado"] = p_estimado
    for coluna in ["baseline", "n_baseline", "d", "variancia_d",
                   "folga_teste", "p_minima_exigida"]:
        df.loc[idx, coluna] = r[coluna]
    df.loc[idx, "entra_no_pacote"] = r["passa_no_teste"]

    df.loc[idx, "motivo"] = np.where(
        ~r["tem_baseline"],
        "reprovada -- cobertura ainda sem baseline (aquecimento)",
        np.where(r["passa_no_teste"],
                 "aprovada -- limite inferior da razão de chances acima de R",
                 "reprovada -- não há confiança de que a razão de chances supere R"))
    return df


def montar_pacotes_por_cliente(df_escorado, coluna_cliente_id="cliente_id",
                               coluna_cobertura_id="cobertura_id"):
    """
    Agrega a decisão por cliente.

    Retorna
    -------
    pd.DataFrame com uma linha por cliente: pacote_recomendado (lista de
    ids), qtd_coberturas. O tamanho do pacote EMERGE dos testes; não há k fixo.
    """
    pacotes = (df_escorado[df_escorado["entra_no_pacote"]]
               .groupby(coluna_cliente_id)[coluna_cobertura_id]
               .apply(list).reset_index(name="pacote_recomendado"))
    pacotes["qtd_coberturas"] = pacotes["pacote_recomendado"].apply(len)
    return pacotes


def tabela_probabilidade_minima(baselines, variancia_eta, n_baseline,
                                razoes_de_chances=(0.7, 1.5), z_critico=1.645):
    """
    Reproduz a tabela da Etapa 5 do pipeline: dado um baseline e variâncias
    de exemplo, qual a probabilidade pontual mínima para aprovar?

        p_min = sigma( logit(b) + ln(R) + z * sqrt( Var[eta] + 1/(n b (1-b)) ) )

    Ferramenta de calibração: ajuda a escolher R vendo, em probabilidade, o
    que cada valor exige.

    Parâmetros
    ----------
    baselines : iterable de floats em (0, 1)
    variancia_eta : float -- Var[eta] suposta (ex.: 0,05).
    n_baseline : int -- observações reservadas supostas (ex.: 1000).
    razoes_de_chances : iterable de R.
    z_critico : float

    Retorna
    -------
    pd.DataFrame: uma linha por baseline; colunas "R=... pontual" e
    "R=... com teste".
    """
    linhas = []
    for b in baselines:
        logit_b = np.log(b / (1 - b))
        var_d = variancia_eta + 1 / (n_baseline * b * (1 - b))
        linha = {"baseline": b}
        for R in razoes_de_chances:
            linha[f"R={R} pontual"] = float(sigmoide(logit_b + np.log(R)))
            linha[f"R={R} com teste"] = float(
                sigmoide(logit_b + np.log(R) + z_critico * np.sqrt(var_d)))
        linhas.append(linha)
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    modelo = carregar_modelo("modelo_coberturas.pkl")
    df_scoring = pd.read_parquet("lote_para_escorar.parquet")

    # R = 0,7: valor de partida sugerido para o piloto (pode ser < 1).
    df_escorado = escorar_lote(df_scoring, modelo,
                               coluna_cobertura_id="cobertura_id",
                               razao_de_chances_minima=0.7)
    pacotes = montar_pacotes_por_cliente(df_escorado)

    colunas_vistas = ["cliente_id", "cobertura_id", "p_estimado", "baseline",
                      "p_minima_exigida", "folga_teste", "entra_no_pacote"]
    print(df_escorado[colunas_vistas].head(20).round(3))
    print()
    print(pacotes.head(10))
