import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, leaves_list
from scipy.spatial.distance import pdist


def clustered_dotplot(adata, genes, groupby='leiden'):

    genes = list(set(genes)) # remove duplicates
    groups = adata.obs[groupby].cat.categories

    # mean expression and percentage expressed for each gene in each group
    mean_expr = pd.DataFrame(index=genes, columns=groups, dtype=float)
    pct_expr = pd.DataFrame(index=genes, columns=groups, dtype=float)

    for group in groups:
        mask = adata.obs[groupby] == group
        subset = adata[mask, genes]
        mean_expr[group] = np.ravel(subset.X.mean(axis=0))
        # Calculate percentage of cells expressing each gene (>0)
        if hasattr(subset.X, 'toarray'):
            pct_expr[group] = (subset.X.toarray() > 0).mean(axis=0) * 100
        else:
            pct_expr[group] = (subset.X > 0).mean(axis=0) * 100

    # cluster genes
    gene_linkage = linkage(pdist(mean_expr.values, metric='correlation'), method='average')
    gene_order = leaves_list(gene_linkage)

    # cluster groups
    group_linkage = linkage(pdist(mean_expr.T.values, metric='correlation'), method='average')
    group_order = leaves_list(group_linkage)

    # reorder genes and clusters
    genes_clustered = [genes[i] for i in gene_order]
    groups_clustered = [groups[i] for i in group_order]
    mean_expr_ordered = mean_expr.loc[genes_clustered, groups_clustered]
    pct_expr_ordered = pct_expr.loc[genes_clustered, groups_clustered]

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.15, 1, 0.05], width_ratios=[0.25, 1],
                          hspace=0.02, wspace=0.1)  # Increased wspace for gap

    # gene dendrogram
    ax_gene_dendro = fig.add_subplot(gs[0, 1])
    dendro_genes = dendrogram(gene_linkage, ax=ax_gene_dendro, no_labels=True,
                              color_threshold=0, above_threshold_color='black')
    ax_gene_dendro.set_xlim([0, len(genes) * 10])
    ax_gene_dendro.axis('off')

    # cluster dendrogram (left)
    ax_group_dendro = fig.add_subplot(gs[1, 0])
    dendro_groups = dendrogram(group_linkage, ax=ax_group_dendro, no_labels=True,
                               orientation='left', color_threshold=0,
                               above_threshold_color='black')
    ax_group_dendro.set_ylim([0, len(groups) * 10])
    xlim = ax_group_dendro.get_xlim()
    ax_group_dendro.set_xlim([xlim[0], xlim[1] * 1.3])

    ax_group_dendro.axis('off')

    ax_main = fig.add_subplot(gs[1, 1])

    mean_expr_norm = (mean_expr_ordered - mean_expr_ordered.min().min()) / \
                     (mean_expr_ordered.max().max() - mean_expr_ordered.min().min())

    for i, gene in enumerate(genes_clustered):
        for j, group in enumerate(groups_clustered):
            size = pct_expr_ordered.loc[gene, group] * 3  # Scale size by percentage
            color_val = mean_expr_norm.loc[gene, group]
            ax_main.scatter(i, j, s=size, c=[plt.cm.Reds(color_val)], 
                           edgecolors='black', linewidths=0.5)

    ax_main.set_xticks(range(len(genes_clustered)))
    ax_main.set_xticklabels(genes_clustered, rotation=90)
    ax_main.set_yticks(range(len(groups_clustered)))
    ax_main.set_yticklabels(groups_clustered)
    ax_main.set_xlim(-0.5, len(genes_clustered) - 0.5)
    ax_main.set_ylim(-0.5, len(groups_clustered) - 0.5)
    ax_main.grid(False)

    plt.show()
