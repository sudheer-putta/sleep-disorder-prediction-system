import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_sleep_disorder_distribution(df):
    plt.figure(figsize=(8, 5))
    sns.countplot(x='Sleep Disorder', data=df)
    plt.title("Distribution of Sleep Disorders")
    plt.xlabel("Sleep Disorder")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def plot_gender_impact_on_sleep_disorders(df):
    plt.figure(figsize=(8, 5))
    sns.countplot(x='Gender', hue='Sleep Disorder', data=df)
    plt.title("Gender vs Sleep Disorders")
    plt.xlabel("Gender")
    plt.ylabel("Count")
    plt.legend(title='Sleep Disorder')
    plt.tight_layout()
    plt.show()

def plot_age_vs_sleep_disorder(df):
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='Sleep Disorder', y='Age', data=df)
    plt.title("Age Distribution Across Sleep Disorders")
    plt.xlabel("Sleep Disorder")
    plt.ylabel("Age")
    plt.tight_layout()
    plt.show()

def plot_occupation_impact(df):
    plt.figure(figsize=(10, 5))
    sns.countplot(x='Occupation', hue='Sleep Disorder', data=df)
    plt.xticks(rotation=45)
    plt.title("Occupation vs Sleep Disorders")
    plt.xlabel("Occupation")
    plt.ylabel("Count")
    plt.legend(title='Sleep Disorder')
    plt.tight_layout()
    plt.show()

def plot_lifestyle_factors(df):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        x='Physical Activity Level',
        y='Stress Level',
        hue='Sleep Disorder',
        data=df
    )
    plt.title("Lifestyle Factors vs Sleep Disorders")
    plt.xlabel("Physical Activity Level")
    plt.ylabel("Stress Level")
    plt.legend(title='Sleep Disorder')
    plt.tight_layout()
    plt.show()

def plot_bmi_and_heart_rate(df):
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='BMI Category', y='Heart Rate', hue='Sleep Disorder', data=df)
    plt.title("BMI Category & Heart Rate vs Sleep Disorder")
    plt.xlabel("BMI Category")
    plt.ylabel("Heart Rate")
    plt.legend(title='Sleep Disorder')
    plt.tight_layout()
    plt.show()

def plot_sleep_duration_quality(df):
    plt.figure(figsize=(12, 5))
    sns.boxplot(x='Sleep Disorder', y='Sleep Duration', data=df)
    plt.title("Sleep Duration vs Sleep Disorder")
    plt.xlabel("Sleep Disorder")
    plt.ylabel("Sleep Duration")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 5))
    sns.boxplot(x='Sleep Disorder', y='Quality of Sleep', data=df)
    plt.title("Sleep Quality vs Sleep Disorder")
    plt.xlabel("Sleep Disorder")
    plt.ylabel("Quality of Sleep")
    plt.tight_layout()
    plt.show()

def plot_feature_importance(feature_importance_df):
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feature_importance_df)
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()