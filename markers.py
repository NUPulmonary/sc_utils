import numpy as np
import pandas as pd


def get_markers(
    anndata,
    groupby,
    key="rank_genes_groups",
    p_val_cutoff=0.05, logfc_cutoff=0.5, pct1_cutoff=0.1
):
    rg = anndata.uns[key]
    names = pd.DataFrame(rg["names"])
    pvals = pd.DataFrame(rg["pvals"])
    pvals_adj = pd.DataFrame(rg["pvals_adj"])
    logfc = pd.DataFrame(rg["logfoldchanges"])

    genes_s = names.stack(future_stack=True).rename("gene")
    pvals_s = pvals.stack(future_stack=True).rename("pvals")
    pvals_adj_s = pvals_adj.stack(future_stack=True).rename("p_val_adj")
    logfc_s = logfc.stack(future_stack=True).rename("avg_logFC")

    markers = (
        pd.concat([genes_s, pvals_s, pvals_adj_s, logfc_s], axis=1)
        .rename_axis(index=["rank", "cluster"])
        .reset_index()
    )
    markers = markers.loc[:, ["cluster", "gene", "pvals", "avg_logFC", "p_val_adj"]]

    markers = markers.loc[
        (markers["avg_logFC"] > logfc_cutoff) &
        (markers["p_val_adj"] < p_val_cutoff)
    ].copy()

    expr_data = anndata.raw if anndata.raw is not None else anndata
    group_values = anndata.obs[groupby].to_numpy()
    pct1 = np.full(len(markers), np.nan, dtype=float)
    pct2 = np.full(len(markers), np.nan, dtype=float)

    for cluster, idx in markers.groupby("cluster", sort=False).indices.items():
        cluster_genes = markers.iloc[idx]["gene"].tolist()
        in_cluster_cells = group_values == cluster
        out_cluster_cells = ~in_cluster_cells
        
        in_cluster_vals = np.asarray((expr_data[in_cluster_cells, cluster_genes].X > 0).sum(axis=0)).ravel() / in_cluster_cells.sum()
        pct1[idx] = in_cluster_vals

        out_cluster_vals = np.asarray((expr_data[out_cluster_cells, cluster_genes].X > 0).sum(axis=0)).ravel() / out_cluster_cells.sum()
        pct2[idx] = out_cluster_vals

    markers["pct.1"] = pct1
    markers["pct.2"] = pct2
    markers = markers.loc[markers["pct.1"] > pct1_cutoff]
    markers = markers.sort_values(by=["cluster", "avg_logFC"], ascending=[True, False])

    return markers
