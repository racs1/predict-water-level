# ==============================================================================
# FUNÇÃO AUXILIAR DE ANÁLISE
# ==============================================================================
def executar_analise_estatistica(df_completo, metrica_coluna, nome_analise):
    print(f"\n{'='*60}")
    print(f"📊 ANÁLISE ESTATÍSTICA: {nome_analise}")
    print(f"{'='*60}")

    data_wide = df_completo.pivot(index='Barragem', columns='Modelo', values=metrica_coluna)

    data_wide = data_wide.dropna(axis=1)

    print(f"Dimensões da análise: {data_wide.shape[0]} Barragens x {data_wide.shape[1]} Modelos")

    result = autorank(data_wide, alpha=0.05, verbose=False, order='ascending')

    print("\n>> Relatório de Inferência:")
    create_report(result)

    print("\n>> Código LaTeX da Tabela de Rankings:")
    latex_table(result)

    print(f"\n>> Gráfico de Distância Crítica ({nome_analise}):")
    fig, ax = plt.subplots(figsize=(12, 4))
    plot_stats(result, ax=ax)
    plt.title(f"Critical Difference Diagram - {nome_analise}", fontsize=14)
    plt.show()

    return result

# ==============================================================================
# EXECUÇÃO PARA MSE E MAPE
# ==============================================================================

# Análise do MSE
if 'df_results' in locals():
    res_mse = executar_analise_estatistica(df_results, 'MSE', 'Mean Squared Error')

# Análise do MAPE
if 'df_results' in locals():
    res_mape = executar_analise_estatistica(df_results, 'MAPE (%)', 'MAPE')