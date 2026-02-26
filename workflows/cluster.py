import argparse
import os

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gig import Ent, EntType, GIGTable
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from utils import Log

log = Log("cluster")


def build_feature_kv(religion, ethnicity, total_population):
    e = ethnicity
    r = religion
    buddhist = r["buddhist"]
    return dict(
        # religion1
        religion1_buddhist=buddhist,
        religion1_hindu=r["hindu"],
        religion1_islam=r["islam"],
        religion1_roman_catholic=r["roman_catholic"],
        religion1_other_christian=r["other_christian"],
        # ethnicity1
        ethnicity1_sinhalese=e["sinhalese"],
        ethnicity1_sl_tamil=e["sl_tamil"],
        ethnicity1_ind_tamil=e["ind_tamil"],
        ethnicity1_sl_moor=e["sl_moor"],
        ethnicity1_malay=e["malay"],
        # religion2
        religion2_all_christian=r["roman_catholic"] + r["other_christian"],
        # ethnicity2
        ethnicity2_all_tamil=e["sl_tamil"] + e["ind_tamil"],
        ethnicity2_all_muslim=e["sl_moor"] + e["malay"],
        # ethnicity and religion
        eth_rel_sinhala_buddhist=buddhist,
        eth_rel_non_sinhala_buddhist=total_population - buddhist,
    )


def get_cluster_vector_for_ent(ent, gig_table_religion, gig_table_ethnicity):
    try:
        religion = ent.gig(gig_table_religion).dict
        ethnicity = ent.gig(gig_table_ethnicity).dict
        total_population = sum(religion.values())
    except Exception as e:
        log.error(f"Error processing {ent.name}: {e}")
        return None
    kv = build_feature_kv(religion, ethnicity, total_population)
    norm_kv = {k: v / total_population for k, v in kv.items()}
    return dict(
        ent=ent,
        total_population=total_population,
        cv=list(norm_kv.values()),
        norm_kv=norm_kv,
    )


def get_cluster_vectors(ent_type):
    gig_table_religion = GIGTable("population-religion", "regions", "2012")
    gig_table_ethnicity = GIGTable("population-ethnicity", "regions", "2012")
    cv_list = [
        cv
        for ent in Ent.list_from_type(ent_type)
        if (
            cv := get_cluster_vector_for_ent(
                ent, gig_table_religion, gig_table_ethnicity
            )
        )
        is not None
    ]
    log.info(f"Generated cluster vectors for {len(cv_list)} entities.")
    return cv_list


def fit_kmeans(cv_list, k):
    vectors = np.array([item["cv"] for item in cv_list])
    weights = np.array(
        [item["total_population"] for item in cv_list], dtype=float
    )
    scaler = StandardScaler()
    scaled_vectors = scaler.fit_transform(vectors)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_vectors, sample_weight=weights)
    return kmeans, scaler, scaled_vectors, labels


def build_cluster_groups(cv_list, labels, scaled_vectors):
    clusters = {}
    for i, item in enumerate(cv_list):
        label = int(labels[i])
        clusters.setdefault(label, []).append(
            (
                item["ent"],
                scaled_vectors[i],
                item["norm_kv"],
                item["total_population"],
            )
        )
    return clusters


def log_cluster_summary(clusters, kmeans, unscaled_centroids, feature_keys):
    for label in sorted(clusters):
        centroid = kmeans.cluster_centers_[label]
        members = clusters[label]
        rep_ent, _, rep_norm_kv, _ = min(
            members, key=lambda x: np.linalg.norm(x[1] - centroid)
        )
        total_population = sum(pop for _, _, _, pop in members)
        ent_names = [e.name for e, _, _, _ in members]
        log.info(f"Cluster {label} ({rep_ent.name}): {', '.join(ent_names)}")
        log.info(f"  Total population: {total_population:,}")
        for k, v in zip(feature_keys, unscaled_centroids[label]):
            log.info(f"    {k}: {v * 100:.1f}%")


def sort_cluster_results(clusters, kmeans, unscaled_centroids, feature_keys):
    sinhala_buddhist_idx = feature_keys.index("eth_rel_sinhala_buddhist")
    sorted_labels = sorted(
        clusters.keys(),
        key=lambda lbl: unscaled_centroids[lbl][sinhala_buddhist_idx],
        reverse=True,
    )
    return {
        new_label: {
            "ents": [e for e, _, _, _ in clusters[old_label]],
            "ent_vectors": [v for _, v, _, _ in clusters[old_label]],
            "centroid": kmeans.cluster_centers_[old_label],
            "representative": min(
                clusters[old_label],
                key=lambda x: np.linalg.norm(
                    x[1] - kmeans.cluster_centers_[old_label]
                ),
            )[0],
            "total_population": sum(
                pop for _, _, _, pop in clusters[old_label]
            ),
        }
        for new_label, old_label in enumerate(sorted_labels)
    }


def cluster(cv_list, k=3):
    kmeans, scaler, scaled_vectors, labels = fit_kmeans(cv_list, k)
    clusters = build_cluster_groups(cv_list, labels, scaled_vectors)
    feature_keys = list(cv_list[0]["norm_kv"].keys())
    unscaled_centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    log_cluster_summary(clusters, kmeans, unscaled_centroids, feature_keys)
    return sort_cluster_results(
        clusters, kmeans, unscaled_centroids, feature_keys
    )


MIN_ALPHA = 0.8


def compute_opacities(ent_vectors, centroid):
    distances = np.array([np.linalg.norm(v - centroid) for v in ent_vectors])
    max_dist = distances.max()
    if max_dist == 0:
        return [1.0] * len(ent_vectors)
    # closest → 1.0, furthest → MIN_ALPHA
    return [1.0 - (1.0 - MIN_ALPHA) * (d / max_dist) for d in distances]


def render_map(cluster_results, title="Clusters", output_path="map.png"):
    colors = plt.cm.tab10.colors

    gdfs = []
    for label, data in cluster_results.items():
        opacities = compute_opacities(data["ent_vectors"], data["centroid"])
        base_color = colors[label % len(colors)]
        for ent, alpha in zip(data["ents"], opacities):
            gdf = ent.geo()
            gdf["cluster"] = label
            gdf["ent_name"] = ent.name
            gdf["facecolor"] = [(*base_color[:3], alpha)] * len(gdf)
            gdfs.append(gdf)

    combined = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))

    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    combined.plot(
        ax=ax,
        color=list(combined["facecolor"]),
        edgecolor="white",
        linewidth=0.5,
    )

    patches = [
        mpatches.Patch(
            color=colors[label % len(colors)],
            label=f"Cluster {label} [{data['representative'].name}]",
        )
        for label, data in sorted(cluster_results.items())
    ]
    ax.legend(handles=patches, loc="lower left", fontsize=9)
    ax.set_title(title, fontsize=14)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    log.info(f"Map saved to {output_path}")
    plt.close()


def main(ent_type, k):
    log.debug(f"{ent_type=}, {k=}")

    cluster_vectors = get_cluster_vectors(ent_type=ent_type)
    cluster_results = cluster(cluster_vectors, k=k)
    os.makedirs("images", exist_ok=True)
    output_path = f"images/{ent_type.name.lower()}_k{k}.png"
    render_map(
        cluster_results,
        title=f"Sri Lanka {ent_type.name.title()} Clusters (k={k})",
        output_path=output_path,
    )


if __name__ == "__main__":
    for ent_type in [
        EntType.PROVINCE,
        EntType.DISTRICT,
        EntType.PD,
        EntType.LG,
    ]:
        for k in range(1, 5 + 1):
            main(
                ent_type=ent_type,
                k=k,
            )
