# Leçon 1 — Construire ton premier neurone artificiel

Tu vas construire un neurone en C# qui prédit une note d’examen à partir du nombre d’heures d’étude. À la fin de la leçon, tu sauras calculer une prédiction, expliquer le rôle du poids et du biais, et comparer le résultat à une note cible.

## 1. Comprendre les données

Le tableau contient cinq exemples. Chaque ligne associe un temps d’étude à une note cible.

| Temps d’étude (heures) | Note cible |
| ---: | ---: |
| 1 | 10 |
| 2 | 20 |
| 3 | 30 |
| 4 | 40 |
| 5 | 50 |

Pour faire une prédiction, le neurone reçoit uniquement le temps d’étude. On utilise la note cible ensuite pour vérifier sa réponse.

## 2. Calculer une prédiction

Ce neurone est linéaire. Il multiplie l’entrée par un poids et ajoute un biais.

```text
note prédite = heures d’étude × poids + biais
```

- Le **poids** indique de combien de points la prédiction change pour chaque heure d’étude supplémentaire.
- Le **biais** correspond à la note prédite pour zéro heure d’étude.

Dans [Neuron.cs](../Lesson1/Neuron.cs), ces deux valeurs sont stockées dans `Weight` et `Bias`. La méthode s’appelle `Predection` dans le projet.

```csharp
public double Predection(double input)
{
    return input * Weight + Bias;
}
```

## 3. Essayer le neurone dans le projet

Dans [Program.cs](../Program.cs), place ces instructions dans le corps de `Main`.

```csharp
Neuron neuron = new Neuron
{
    Weight = 10.0,
    Bias = 0.0
};

Console.WriteLine(neuron.Predection(5));
```

Depuis la racine du dépôt, lance le projet.

```powershell
dotnet run --project .\ExamPrediction.csproj
```

Le programme affiche `50`, car `5 × 10 + 0 = 50`. Avec ces paramètres, le neurone retrouve les cinq notes du tableau. Tu as choisi le poids et le biais à la main en observant les exemples. Lors d’un entraînement, un algorithme ajuste ces paramètres à partir des données.

## 4. Mesurer l’erreur

Pour voir l’effet d’un poids moins adapté, fixe `Weight` à `8.0` et garde `Bias` à `0.0`. Pour cinq heures, la prédiction vaut `40` alors que la cible vaut `50`.

```text
erreur = prédiction − cible = 40 − 50 = −10
```

Le signe négatif indique que le neurone sous-estime la note de 10 points.

## À toi de jouer

1. Avec un poids de `8.0` et un biais de `0.0`, calcule la prédiction et l’erreur pour trois heures. Vérifie la prédiction avec le programme.
2. Garde le poids à `8.0` et choisis un biais qui donne exactement `50` pour cinq heures. Vérifie ensuite le résultat pour une heure.

<details>
<summary>Correction</summary>

1. Pour trois heures, la prédiction vaut `3 × 8 = 24`. La cible vaut `30`, donc l’erreur vaut `−6`.
2. Un biais de `10.0` donne `5 × 8 + 10 = 50`. Pour une heure, la prédiction vaut `1 × 8 + 10 = 18`, contre une cible de `10`. Un paramétrage qui fonctionne pour un exemple peut produire une erreur sur les autres.

</details>

Pour appliquer le même calcul à un autre sujet, le fichier [data.json](../Lesson1/data.json) contient 100 exemples synthétiques sur la population du Maroc. L’entrée `year` est l’année et la cible `population` est le nombre d’habitants simulé. Les valeurs ont été inventées pour l’exercice.
