"""Notebook-faithful labels, metrics and recommendations."""

APP_TITLE = "26RP01265 JEAN LUC — UNSUPERVISED MACHINE LEARNING"
APP_NAME = "26RP01265-Jean-Luc-machinelearning"
AUTHOR_NAME = "TUYIZERE Jean Luc"
STUDENT_ID = "26RP01265"
GITHUB_REPO = "https://github.com/TuyFred/26RP01265-Jean-Luc-machinelearning"

ISOKO_FEATURES = [
    "Age",
    "MonthlyIncome_RWF",
    "VisitsPerMonth",
    "AvgBasket_RWF",
    "MoMoPayment_Percent",
    "Distance_km",
    "Membership_Months",
]

ISOKO_CLUSTER_NAMES = {
    0: "High-Value Big-Basket Shoppers",
    1: "Middle-Income Occasional Shoppers",
    2: "Loyal Nearby Frequent Shoppers",
    3: "Young Mobile Money Shoppers",
}

ISOKO_CLUSTER_TRAITS = {
    0: "Highest income and the largest basket. They visit about 5 times a month and live furthest from the shop.",
    1: "Middle income and a medium basket. They visit about 6 times a month and live a moderate distance away.",
    2: "Oldest group. They visit often, spend small baskets, live closest to the shop, and use Mobile Money the least.",
    3: "Youngest group. Low income, small basket, few visits, newest members, and the highest Mobile Money use.",
}

ISOKO_CLUSTER_ACTIONS = {
    0: "Offer bulk-buy discounts and delivery for high-value shoppers who live further away.",
    1: "Use mid-size promotions and loyalty points to raise visit frequency.",
    2: "Give member prices on daily essentials to raise the basket. Do not rely on Mobile Money-only campaigns.",
    3: "Run Mobile Money promotions and first-membership offers to bring young shoppers back more often.",
}

ISOKO_REPORT = {
    "original_rows": 305,
    "unique_customers": 300,
    "n_clusters": 4,
    "silhouette": 0.540,
    "kmeans_random_state": 42,
    "kmeans_n_init": 10,
}

WATER_FEATURES = [
    "distance_to_water_km",
    "households_per_water_point",
    "supply_hours_per_day",
    "pct_households_connected",
    "avg_use_m3_per_hh_month",
    "non_revenue_water_pct",
]

WATER_CLUSTER_NAMES = {
    0: "Far Crowded Low-Service Areas",
    1: "Nearby Well-Served Areas",
    2: "Middle Service High Water-Loss Areas",
}

WATER_CLUSTER_TRAITS = {
    0: "Furthest from water, most households per water point, few supply hours, low connection, and low household use.",
    1: "Closest to water, few households per water point, long supply hours, high connection, and high household use.",
    2: "Middle distance, middle service, and the highest non-revenue water.",
}

WATER_CLUSTER_ACTIONS = {
    0: "Add water points closer to households and raise daily supply hours.",
    1: "Keep current service levels and protect the high connection rate.",
    2: "Find and repair leaks, and reduce non-revenue water.",
}

WATER_REPORT = {
    "original_rows": 185,
    "n_clusters": 3,
    "silhouette": 0.536,
    "kmeans_random_state": 42,
    "kmeans_n_init": 10,
}

GENDER_OPTIONS = ["Female", "Male"]
DISTRICT_OPTIONS = ["Gasabo", "Kicukiro", "Nyarugenge"]
