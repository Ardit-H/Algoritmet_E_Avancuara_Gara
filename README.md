# Algoritmet_E_Avancuara_Gara

Zgjidhja jonë për garën e **Street Cleaning (CLIPP)**: një algoritëm i vetëm,
deterministik (pa randomness), në një skedar të vetëm (`street_cleaning.py`).
Kombinon metoda ekzakte dhe heuristike dhe kthen zgjidhjen më të mirë që gjen,
bashkë me kufirin e sipërm të provuar.

## Rezultatet në instancat e garës

| Instanca | Kryqëzime | Rrugë | Automjete | α | Rezultati | Kufiri i sipërm |
|---|---|---|---|---|---|---|
| j | 100 | 400 | 8 (1S 3M 4L) | 0.3 | **0.794256** | 0.949107 |
| k | 140 | 700 | 10 (4S 3M 3L) | 0.5 | **0.813146** | 0.937334 |
| m | 200 | 1200 | 12 (4S 1M 7L) | 0.7 | **0.768189** | 0.918334 |

Të tria zgjidhjet janë të vlefshme: të gjitha rrugët M janë pastruar dhe asnjë
automjet nuk e kalon kohën T. Janë kontrolluar me validatorin dhe me një
kontrollues të pavarur. Skedarët e zgjidhjeve janë te `solutions/`.

Këto instanca janë shumë të ngushta: pastrimi i rrugëve M zë rreth 67% të
kohës së të gjithë flotës. Për to algoritmi lejon përkohësisht tejkalimin e
kohës T dhe e zvogëlon deri në zero (zhvendosje dhe shkëmbime rrugësh, blloqe,
ruin & recreate deterministik, rrugimi së pari i rrugëve që kërkojnë automjete
M ose L), pastaj i përmirëson rrugët dhe shton rrugët O.

## Ekzekutimi

Kërkon Python 3.10 ose më të ri. Përdor vetëm librarinë standarde.

```
python street_cleaning.py instances/k.txt
```

Zgjidhja shkruhet te `data/output/<emri>_solution.txt` dhe rezultati printohet.

Testet:

```
python -m unittest tests.test_street_cleaning
```

## Determinizmi

Kodi nuk përdor numra të rastësishëm dhe as kufij kohe. Çdo hap ka një kufi
të fiksuar pune (nyje, raunde, lëvizje), prandaj e njëjta instancë jep
gjithmonë të njëjtën zgjidhje në çdo kompjuter. E kemi kontrolluar duke
ekzekutuar me vlera të ndryshme të `PYTHONHASHSEED`: zgjidhjet dalin identike
bajt për bajt.

## Si funksionon

1. **Caktimi optimal i pastrimit:** kur rrugët e automjeteve janë fiksuar,
   çdo rrugë i jepet automjetit që i jep më shumë pikë (M gjithmonë, O vetëm
   kur sjell pikë pozitive).
2. **Kufiri i sipërm:** maksimumi teorik i pikëve. Kur zgjidhja e arrin,
   është optimale e provuar dhe algoritmi ndalet.
3. **Metoda ekzakte** për instanca të vogla ose me strukturë të veçantë:
   branch-and-bound, Held-Karp, knapsack mbi pemë, degë të pavarura nga depoja.
4. **Tur i madh + Split DP:** një tur i ndarë optimalisht mes automjeteve.
5. **Ndërtim dhe përmirësim**, kur kufiri nuk arrihet: futje paralele e rrugëve,
   DP me memoizim dhe kërkim lokal, pastaj polish me Or-opt, 2-opt, swap,
   relocate, 2-opt*, block LNS, dritare ekzakte dhe mbushje me rrugë O.
6. **Kërkim final:** branch-and-bound i nisur nga zgjidhja më e mirë, me
   buxhet të fiksuar nyjesh.

## Struktura

```
street_cleaning.py   algoritmi i plotë dhe ekzekutimi nga komanda
instances/           instancat e garës
solutions/           zgjidhjet e gatshme
tests/               testet
```
