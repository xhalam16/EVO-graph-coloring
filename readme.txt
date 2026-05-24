Barvení grafu pomocí GA

    - Autor: Marek Halamka (xhalam16)
    - Předmět: EVO
    - Akademický rok: 2025/2026
    - Jazyk: Python 3

Zdrojové kódy (složka src/):

    Všechny níže uvedené soubory jsou _vlastní dílo_.

    - argParse.py - zpracování argumentů z příkazové řádky
    - graph.py - načítání grafů z DIMACS formátu, vizualizace, určování konfliktů a další pomocné funkce
    - crossover.py - implementace operátorů křížení
    - mutation.py - implementace operátorů mutace
    - stats.py - pomocné funkce pro práci se statistikami získanými během evoluce (ukládání, načítání, vizualizace)
    - visualize.py - spustitelný pomocný skript pro vizualizaci výsledků experimentu
    - hyperparams_winner.py - spustitelný pomocný skript, který z poskytnutých statistik (výsledků algoritmu) určí nejlepší hyperparametry
    - statistical_tests.py - spustitelný pomocný skript pro provedení statistických testů mezi (pevně danými) konfiguracemi GA
    - app.py - hlavní spustitelný skript pro spuštění genetického algoritmu nad grafem

Zdrojová data (složka data/):

    - Obsahuje různé grafy ve formátu DIMACS (.col), které budou použity pro testování a vizualizaci výsledků
    - !! Převzato z: https://mat.tepper.cmu.edu/COLOR/instances.html !!

Spuštění skriptů:

    - Hlavní skript má následující parametry příkazové řádky:
        - --graph: název grafu (bez přípony .col) z adresáře data/
        - --individuals: počet jedinců v populaci
        - --gens: počet generací, po které bude GA _maximálně_ evolvovat
        - --runs: počet nezávislých běhů pro _každé_ nastavení K (aktuálního počtu barev)
        - --crossover: typ křížení (uniform, conflict_directed)
        - --mutation: typ mutace (random, roulette)
        - --p_mut: pravděpodobnost mutace (0.0 - 1.0)
        - --p_cross: pravděpodobnost křížení (0.0 - 1.0)
        - --k_upper: horní limit pro počet barev K (výchozí: |V|/2)
        - --k_lower: dolní limit pro počet barev K (výchozí: 1)
        - --seed: možnost nastavení seedu pro reprodukovatelnost (poznámka: každý z `runs` běhů bude mít odlišný seed, který ale deterministicky vychází ze zadaného)
        - --statistical: pokud je tento flag nastaven, vždy proběhne všech `runs` běhů, i když se v předešlém běhu podařilo nalézt řešení pro dané K
        - --processes: počet procesů pro paralelní běh (výchozí 1)

        - Příklad spuštění:
            `python src/app.py --graph david --individuals 100 --gens 1000 --runs 10 --crossover uniform --mutation random --p_mut 0.01 --p_cross 0.9 --k_lower 11 --k_upper 50 --seed 42 --statistical --processes 4`
        - Skript uloží nashromážděné statistiky ve formátu .npz do složky results/ s názvem souboru odpovídajícím parametrům skriptu.

    - Skript `visualize.py` má následující parametry příkazové řádky:
        - --results: cesta k souboru se statistikami (výstup z `app.py`)
        - --output_mode: způsob výstupu vizualizací (`show` zobrazí grafy, `save_single` uloží grafy do jednoho .png souboru, `save_separate` uloží každý graf do zvláštního souboru). Pokud existuje nejlepší řešení (fitness=0), a je nastaveno `show`, bude vizualizováno i toto řešení pomocí obarveného grafu.

        - Příklad spuštění:
            `python src/visualize.py --results results/DSJC250.1__pop=500_gens=4000_pmut=0.02_pcross=0.9_mut=roulette_cross=conflict_directed_seed=42_20260524_091158.npz --output_mode show`

    - Skript `hyperparams_winner.py` má následující parametry příkazové řádky:
        - --directory: cesta k adresáři s výsledky (soubory .npz, název souboru kóduje parametry konfigurace GA)
        - --visualize: pokud je tento flag nastaven, bude vygenerována vizualizace porovnání v podobě heatmap

        - Příklad spuštění:
            `python src/hyperparams_winner.py --directory results/hyperparam_search --visualize`

    - Skript `statistical_tests.py` _nemá_ žádné argumenty příkazové řádky, jelikož složí pouze pro porovnání dvou _pevně určených_ konfigurací (viz. prezentace.pdf)

Použité knihovny:

    - Viz soubor `requirements.txt` pro kompletní seznam.
    - Hlavní knihovny: numpy, pygad (implementace GA), networkx (práce s grafy), matplotlib, seaborn, multiprocessing (pro paralelizaci), scipy (pro statistické testy), argparse
