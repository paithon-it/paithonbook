---
titolo_ricerca: "Pandas e Matplotlib: dati, tabelle e grafici"
descrizione: "Come si preparano e si guardano i dati prima di addestrare un
  modello: DataFrame, filtri, raggruppamenti, valori mancanti e grafici con
  Matplotlib."
---
# Pandas e Matplotlib: dati e visualizzazione

Prima di addestrare un modello bisogna lavorare sui dati, e nella pratica
questa fase richiede gran parte del tempo di chi fa machine learning. I dati
arrivano grezzi (l'esportazione degli ordini dal gestionale di un'azienda, uno
storico delle vendite, le registrazioni di alcuni sensori) e vanno portati in
una forma pulita e ordinata, che si possa esplorare. In Python gli strumenti
che si usano quasi sempre sono due: **Pandas**, per manipolare le tabelle, e
**Matplotlib**, per tradurle in grafici. Pandas si appoggia a NumPy: aggiunge
all'array le etichette e le colonne, e ne fa una sorta di foglio di calcolo
programmabile.

## Series e DataFrame: la tabella come oggetto

Pandas si fonda su due strutture di dati. Una **Series** è una colonna, cioè
una sequenza di valori, ciascuno con la propria etichetta; l'insieme delle
etichette si chiama **indice**. Un **DataFrame** è una tabella intera, formata
da più Series affiancate che condividono lo stesso indice di riga.

Si noti che la parola *indice* ha qui un significato diverso da quello che
aveva in NumPy. In NumPy l'indice era il numero della posizione (`x[0]` è il
primo elemento); in Pandas è un'etichetta associata alla riga, che può essere
anche una data o un nome e che resta la stessa quando le righe si riordinano.

```{figure} ../figures/pandas-series-dataframe.svg
:name: fig-series-dataframe
:alt: "A sinistra un DataFrame con sei righe e quattro colonne: nome, eta, citta, spesa, per Ada, Bruno, Carla, Dario, Elena e Furio. Sul fianco sinistro, in terracotta, la fascia delle etichette di riga, 0, 1, 2, 3, 4, 5, che pandas ha messo da sé perché il file non ne portava. Due caselle sono NaN: l'età di Bruno e la spesa di Dario. Le età si leggono 34.0, 41.0, 36.0, 52.0, 23.0, in virgola mobile. La colonna della spesa è tinta di ocra. Una freccia etichettata «si estrae la colonna» e df tra quadre spesa la porta a destra, dove la stessa colonna compare da sola come Series: sei valori, 120.5, 89.0, 240.0, NaN, 310.0, 74.9, e accanto a ciascuno la stessa etichetta di riga che aveva nella tabella, da 0 a 5."
:width: 94%

Una colonna estratta da un DataFrame è una Series, e conserva l'indice della
tabella. È l'indice condiviso a permettere di riallineare i dati senza
preoccuparsi dell'ordine delle righe.
```

Nella {numref}`fig-series-dataframe` l'elemento da tenere a mente è la fascia
di etichette sul lato sinistro: è l'indice, e non è una colonna. Pandas
riconosce ogni riga dalla sua etichetta, e [l'etichetta resta associata ai dati
quando si filtra, si ordina o si estrae una colonna]{.pt-matita}.

`````{tab} Elementare

Un DataFrame somiglia a un foglio Excel comandato dal codice. Ogni colonna ha
un'intestazione (`nome`, `eta`, `citta`, `spesa`, scritte senza accenti, come
si fa di solito con i nomi delle colonne) e ogni riga è un cliente. Invece di
cliccare con il mouse, però, dai le istruzioni per iscritto:

```python
import pandas as pd

df = pd.DataFrame({
    "nome":  ["Ada", "Carla", "Furio"],
    "eta":   [34, 41, 23],
    "citta": ["Milano", "Milano", "Torino"],
    "spesa": [120.5, 240.0, 74.9],
})
```

Il contenuto delle graffe è un dizionario, la struttura che hai già incontrato
nelle {doc}`basi del linguaggio </Python/basi>`. Le sue chiavi diventano i nomi
delle colonne, e a ciascuna chiave corrisponde la lista dei dati di quella
colonna, dall'alto in basso. Ogni colonna è una Series, e le colonne insieme
formano la tabella.

All'interno di una colonna i valori sono di norma tutti dello stesso tipo,
numeri con numeri e testo con testo. È la stessa regola dell'array di NumPy,
applicata a una colonna alla volta, ed è ciò che permette a Pandas di affidare
i calcoli a NumPy.

Rispetto a Excel, il vantaggio è che ogni operazione resta scritta e si può
ripetere: la scrivi una volta e la riesegui su un milione di righe senza
cambiare nulla.

Un'altra differenza da Excel riguarda le etichette di riga, che Pandas usa per
mettere in corrispondenza i dati. Se accosti due elenchi di clienti scritti in
ordine diverso, le righe si appaiano per etichetta, come quando si confrontano
due registri cercando lo stesso nome in entrambi. Se un nome compare in un
registro solo, la casella accanto a quel nome resta vuota, e non riceve il dato
di un altro cliente. Ed è meglio così, perché una casella vuota si nota subito,
mentre uno scambio di persona no.

`````

`````{tab} Superiore

Un `DataFrame` è una collezione di `Series` allineate su un `Index` comune. Ogni
colonna ha un proprio `dtype` omogeneo (`int64`, `float64`, `str`, `category`,
`datetime64`), e questa omogeneità permette a Pandas di eseguire le operazioni
vettoriali colonna per colonna appoggiandosi a NumPy.

In particolare, il dtype del testo è cambiato di recente, e in rete si trova
molto materiale che descrive ancora quello vecchio. Da Pandas 3.0 una colonna
di testo ha dtype `str`. Se è installato `pyarrow`, i suoi dati sono
memorizzati in formato Arrow, molto più compatto e veloce del vecchio `object`,
in cui ogni cella era un oggetto Python a sé; senza `pyarrow` il dtype è lo
stesso, ma i dati restano oggetti Python. Il dtype `object` esiste ancora per
le colonne che mescolano tipi diversi, ma non è più quello del testo.

L'indice è una struttura di etichette, eventualmente gerarchica (`MultiIndex`),
che Pandas usa per l'allineamento automatico; il numero di riga ne è soltanto
il caso più semplice. Nella somma di due Series, ad esempio, gli elementi si
appaiano per etichetta e non per posizione, e dove le etichette non combaciano
il risultato è `NaN`. Si evitano così i disallineamenti tipici degli array
grezzi, nei quali due vettori si sommano per posizione anche quando le righe
non si corrispondono.

`````

## Caricare e ispezionare i dati

Nel lavoro reale non digiti i dati a mano, ma li carichi da un file. Il formato
più comune è il **CSV** (*comma-separated values*), un semplice file di testo
in cui i valori sono separati da virgole; quasi ogni programma sa esportare una
tabella in questo formato. La funzione `read_csv` lo legge con una sola riga di
codice, e riconosce da sé i tipi delle colonne e le intestazioni.

Il CSV che Excel produce in Italia, però, usa spesso il punto e virgola come
separatore e la virgola per i decimali. In questo caso separatore e decimali
vanno dichiarati: `read_csv("file.csv", sep=";", decimal=",")`. Se poi il file
contiene lettere accentate ed è stato salvato come «CSV» semplice (e non come
«CSV UTF-8»), la sua codifica è quella di Windows, e serve anche l'opzione
`encoding="cp1252"`; senza di essa `read_csv` si ferma con un
`UnicodeDecodeError`.

Per provare i comandi creiamo un file di esempio, così che tutti i numeri che
seguono si possano riprodurre:

```python
import pandas as pd

pd.DataFrame({
    "nome":  ["Ada", "Bruno", "Carla", "Dario", "Elena", "Furio"],
    "eta":   [34, None, 41, 36, 52, 23],
    "citta": ["Milano", "Torino", "Milano", "Napoli", "Milano", "Torino"],
    "spesa": [120.5, 89.0, 240.0, None, 310.0, 74.9],
}).to_csv("vendite.csv", index=False)  # index=False: le etichette di riga
                                       # qui sono 0, 1, 2..., e nel file non
                                       # servono
```

Da questo punto in avanti `df` indica la tabella caricata dal file, e non più
quella scritta a mano. Il nome resta lo stesso perché `df` (da *dataframe*) è
la sigla convenzionale della tabella su cui si sta lavorando. La tabella degli
esempi ha sei clienti e quattro colonne (`nome`, `eta`, `citta`, `spesa`), con
un paio di caselle lasciate vuote di proposito, perché nei dati reali qualche
casella vuota c'è quasi sempre.

Per un primo sguardo ai dati bastano tre comandi, e il primo è `head()`.

```python
df = pd.read_csv("vendite.csv")   # il file va cercato dove sta girando il
                                  # programma: stessa cartella, oppure il
                                  # percorso completo ("dati/vendite.csv")

print(df.head())   # prime 5 righe: uno sguardo veloce
```

```text
    nome   eta   citta  spesa
0    Ada  34.0  Milano  120.5
1  Bruno   NaN  Torino   89.0
2  Carla  41.0  Milano  240.0
3  Dario  36.0  Napoli    NaN
4  Elena  52.0  Milano  310.0
```

Oltre ai dati, nell'uscita osserviamo due cose. La prima è la colonna senza
intestazione a sinistra, con 0, 1, 2, 3, 4: è l'indice, cioè le etichette di
riga che Pandas ha inserito da sé perché il file non ne conteneva. La seconda
riguarda i due `NaN`, cioè le caselle vuote, che spiegano anche perché l'età
compare come 34.0 invece che come 34. Una casella vuota non è un numero intero,
e per tenerla nella stessa colonna degli altri valori Pandas converte l'intera
colonna in numeri con la virgola.

Gli altri due comandi, `info()` e `describe()`, riassumono la tabella intera.
Una parte del riassunto, il tipo di ogni colonna, si può anche leggere da sola:

```python
print(df.dtypes)
```

```text
nome         str
eta      float64
citta        str
spesa    float64
dtype: object
```

Con `info()` e `describe()` il primo sguardo si completa:

```python
df.info()        # colonne, tipo, quante caselle sono piene, memoria
df.describe()    # media, deviazione standard, minimo, massimo e quartili
```

Questi tre metodi aprono quasi ogni analisi. `head()` mostra che aspetto hanno
i dati; `info()` dice quanti sono e dove mancano dei valori; `describe()`
riporta, per ogni colonna numerica, il conteggio, la media, la deviazione
standard (quanto i valori si disperdono attorno alla media), il minimo, il
massimo e i quartili (i valori che dividono i dati in quattro parti uguali).
Insieme bastano a scoprire, prima di costruire un modello, colonne vuote, tipi
sbagliati e valori impossibili.

## Selezionare, filtrare, creare colonne

Caricata la tabella, la si interroga. Tre operazioni ricorrono di continuo:
selezionare una colonna, tenere soltanto le righe che soddisfano una condizione
e calcolare una colonna nuova a partire dalle altre. Nell'esempio la colonna
nuova è la spesa comprensiva di IVA: l'imposta è del 22 per cento, e per
aggiungerla si moltiplica la spesa per 1,22.

```python
df["spesa"]                    # una colonna (Series)
df[df["eta"] > 30]             # filtro booleano: solo gli over 30
df["spesa_iva"] = df["spesa"] * 1.22   # nuova colonna calcolata
```

`````{tab} Elementare

Delle tre operazioni, la più importante è il filtro. L'espressione
`df["eta"] > 30` non restituisce un numero, ma una colonna di valori
`True`/`False`, uno per riga. Se la metti fra le parentesi quadre del
DataFrame, chiedi a Pandas di tenere soltanto le righe in cui il valore è
`True`. Il filtro funziona come un colino: la condizione decide che cosa passa
e che cosa resta fuori.

Puoi combinare più condizioni con `&` («e») e `|` («o»), e ciascuna va
racchiusa fra parentesi tonde proprie, altrimenti Python legge la riga in un
altro modo e risponde con un errore:

```python
df[(df["eta"] > 30) & (df["citta"] == "Milano")]
```

La tabella di partenza è la pentola: quello che versi attraverso il colino
finisce in una ciotola a parte, che è un recipiente diverso. Lo stesso accade
con il filtro: [la tabella filtrata è una copia]{.pt-matita}. Se scrivi un
valore nella copia, la tabella di partenza resta com'era; il programma non si
ferma, e la modifica va a buon fine, ma nel recipiente sbagliato. Questa è la
riga che produce l'errore:

```python
df[df["eta"] > 30]["spesa"] = 0       # scrive sulla ciotola, non sulla pentola
```

In NumPy la riga `x[x > 25] = 0`, con una sola coppia di quadre, scriveva
sull'array originale. Qui le coppie di quadre sono due, una dopo l'altra: la
prima prepara la ciotola, la seconda ci scrive dentro. Pandas segnala il
problema con un avviso, ma in mezzo a mille righe di uscita nessuno lo legge.

Per scrivere sulla tabella originale esiste uno strumento apposito, `.loc`, che
seleziona le righe e le modifica nel punto in cui si trovano. Fra le sue quadre
si scrive prima la condizione sulle righe e poi il nome della colonna. Ad
esempio, `df.loc[df["eta"] > 30, "spesa"] = 0` azzera la spesa di chi ha più di
trent'anni nella tabella vera, e non in una ciotola a parte.

`````

`````{tab} Superiore

Il filtro booleano è il cosiddetto *boolean masking*: la Series di condizione è
un vettore di `bool` che indicizza il DataFrame, come in NumPy. Le condizioni
si combinano con gli operatori bit a bit `&`, `|`, `~`, e non con `and`/`or` di
Python, che non sono vettorizzati; le parentesi sono obbligatorie a causa della
precedenza degli operatori.

Per selezionare si usano gli accessor `.loc[righe, colonne]`, che opera per
etichetta, e `.iloc[...]`, che opera per posizione intera. Sono due accessor
distinti, che non si mescolano nella stessa selezione e restano il modo
canonico e non ambiguo di indicizzare. Rispetto alle fette di Python e NumPy
c'è però una differenza: nelle fette per etichetta di `.loc` il secondo estremo
è incluso (`df.loc[0:2]` restituisce tre righe), mentre `.iloc[0:2]`, per
posizione, ne restituisce due.

Una regola evita l'errore più frequente: per *leggere* va bene
qualunque forma, per scrivere si usa `.loc`. L'espressione `df[df["eta"] > 30]`
produce infatti un oggetto nuovo, e `df[df["eta"] > 30]["spesa"] = 0` modifica
quell'oggetto, lasciando `df` com'era. Pandas 3 segnala l'assegnazione con un
`ChainedAssignmentError` che, malgrado il nome, viene *emesso* come avviso e
non *sollevato* come errore: il programma non si ferma, e la modifica che si
credeva di aver fatto non c'è. In uno script che filtra gli avvisi, o in un
notebook con mille righe di output, l'assegnazione sbagliata passa inosservata.

Per fermare il programma si può trasformare l'avviso in un errore vero
con `warnings.simplefilter("error", pd.errors.ChainedAssignmentError)`,
una riga da mettere in cima a uno script che lavora su dati reali. [La forma
che funziona è una sola, `df.loc[df["eta"] > 30, "spesa"] = 0`, perché
seleziona e assegna in un unico passo]{.pt-matita}.

Da Pandas 3 il comportamento predefinito è il Copy-on-Write: ogni oggetto
derivato si comporta come una copia indipendente, e i dati vengono copiati
soltanto quando qualcuno vi scrive. Una copia, quindi, non scrive mai
sull'originale, e il vecchio `SettingWithCopyWarning` non esiste più. Chi
consulta materiale in rete tenga presente che il classico «a volte funziona»
dei tutorial di due anni fa non descrive più il comportamento attuale.

Indipendentemente dal Copy-on-Write, i metodi di Pandas di norma
restituiscono un oggetto nuovo e lasciano invariato quello di partenza. Ad
esempio, `df.dropna()` e `df["eta"].fillna(...)` non modificano `df` finché
il risultato non viene assegnato (`df = df.dropna()`).

`````

## Raggruppare e aggregare

Quasi ogni analisi, prima o poi, arriva alla stessa domanda: *quanto vale
questa grandezza, suddivisa per categoria?* Ne sono esempi la spesa media per
città, il numero di ordini per mese, l'errore medio per classe. Per rispondere
si segue lo schema **split-apply-combine**: si dividono i dati in gruppi, si
applica una funzione a ciascun gruppo e si ricompone il risultato.

```{figure} ../figures/pandas-selezione-filtri-groupby.svg
:name: fig-split-apply-combine
:alt: "Le tre mosse in fila, da sinistra a destra. A sinistra la tabella di sei clienti, una riga per ciascuno, con la città e la spesa: Milano 120.5, Torino 89.0, Milano 240.0, Napoli NaN, Milano 310.0, Torino 74.9, e ogni riga tinta del colore della sua città. Tre frecce la dividono in tre gruppi: Milano con tre righe, Napoli con una sola, che porta NaN, Torino con due. Su ogni gruppo una freccia etichettata «la media» lo riduce a un numero: 223.50 per Milano, NaN per Napoli, 81.95 per Torino. Tre frecce ricompongono i tre numeri in una tabella finale di tre righe, dove la città non è più una colonna ma l'etichetta di riga."
:width: 100%

I tre passi uno dopo l'altro: la tabella finale ha una riga per gruppo, e la
colonna secondo cui si sono divisi i dati è diventata il suo indice.
```

```python
print(df.groupby("citta")["spesa"].mean())    # spesa media per città
```

```text
citta
Milano    223.50
Napoli       NaN
Torino     81.95
Name: spesa, dtype: float64
```

```python
df.groupby("citta").agg(
    spesa_media=("spesa", "mean"),     # una colonna nuova, che chiamo io
    clienti=("nome", "count"),         # (da quale colonna, con quale conto)
)
```

La riga del primo esempio è una catena di punti e di quadre, e si legge da
sinistra a destra come una frase, un pezzo alla volta: «prendi `df`,
raggruppalo per città, del risultato tieni la colonna `spesa`, e di quella
calcola la media». Ogni pezzo lavora su ciò che ha prodotto il pezzo
precedente, e questo modo di concatenare le operazioni è lo stile abituale di
Pandas.

Il secondo esempio calcola due riassunti in una volta sola e dà a ciascuno il
nome che si preferisce. A sinistra dell'uguale si scrive il nome della colonna
del risultato, a destra la coppia «da quale colonna prendere i valori, quale
calcolo applicare».

Le tre città compaiono nel risultato in ordine alfabetico, e non nell'ordine
del file, perché `groupby` ordina le chiavi, a meno che non gli si passi
`sort=False`.

Per Napoli il risultato è `NaN`, anche se le funzioni di riassunto di Pandas
saltano le caselle vuote: in una colonna con due numeri e una casella vuota,
la media si calcola sui due numeri. L'unico cliente di Napoli, però, ha la
spesa mancante, e senza nemmeno un valore da mediare la media non esiste.

L'ultimo passaggio della {numref}`fig-split-apply-combine` è quello che si
tende a dimenticare: [dopo un `groupby` la colonna di raggruppamento diventa
l'indice, e smette di essere una colonna]{.pt-matita}. Da quel momento una riga
del risultato si individua con la sua etichetta, e non con il valore di una
colonna.

Da qui nasce gran parte dei `KeyError` che compaiono dopo un raggruppamento
(`KeyError` è l'errore con cui Python segnala «questo nome qui dentro non
c'è»). Il modo più rapido di provocarlo è chiedere la colonna `"citta"` al
risultato di un raggruppamento per città; nella tabella di partenza, che il
raggruppamento non modifica, quella colonna c'è ancora. Per conservare la città
come colonna nel risultato si passa l'opzione `as_index=False`
(`df.groupby("citta", as_index=False)["spesa"].mean()`), oppure si chiama
`.reset_index()` sul risultato.

`````{tab} Elementare

`groupby("citta")` mette in scatole separate tutte le righe di Milano, tutte
quelle di Torino e così via; poi `.mean()` calcola la media dentro ogni
scatola. Il risultato è una piccola tabella con una riga per città, cioè il
riassunto che cercavi. In Excel lo stesso risultato si ottiene con le *tabelle
pivot*, trascinando le colonne con il mouse; qui basta una riga di codice, che
si può rileggere e rieseguire.

`````

`````{tab} Superiore

Formalmente, `groupby` partiziona le righe secondo una o più chiavi e applica a
ogni gruppo $g$ una funzione di aggregazione. Ad esempio, la media del gruppo
con valori $\{x_1,\dots,x_{n_g}\}$ è

$$
\bar{x}_g = \frac{1}{n_g}\sum_{i=1}^{n_g} x_i ,
$$

dove $n_g$ è il numero dei valori presenti nel gruppo, e non quello delle sue
righe: con `skipna=True`, che è il comportamento predefinito, `mean` scarta i
valori mancanti prima di sommare e prima di dividere. Ne segue che su un gruppo
privo di valori la somma vale zero e il divisore anche, e il rapporto zero su
zero dà il `NaN` di Napoli.

Oltre a `mean` sono disponibili `sum`, `count`, `std`, `min`, `max`, `median` e
funzioni arbitrarie tramite `agg`/`apply`. In particolare, `std` di Pandas
divide per $n_g - 1$ (`ddof=1`, come `describe()`), mentre `np.std` divide per
$n_g$ (`ddof=0`): sugli stessi dati le due funzioni danno quindi risultati
diversi.

Le aggregazioni indicate con una stringa (`"mean"`, `"sum"`) vengono eseguite
in codice compilato. Una funzione Python passata ad `apply`, invece, viene
chiamata una volta per gruppo, o per riga con `axis=1`, e reintroduce nel ciclo
l'interprete, che la vettorizzazione aveva tolto.

Il metodo `agg` con argomenti nominati (*named aggregation*) produce colonne con
un nome esplicito, e rende così il risultato pronto per un report o per un
incrocio con un'altra tabella (il `merge`, l'equivalente Pandas della `JOIN`
dei database).

L'incrocio appaia le righe di due tabelle che hanno lo stesso valore in una
colonna, e il parametro `how` stabilisce che cosa fare delle righe senza
corrispondenza: `inner` le scarta da tutte e due le parti; `left` tiene tutte
le righe della tabella di sinistra e riempie con `NaN` le colonne dell'altra;
`right` fa il contrario; `outer` le tiene tutte. Consideriamo una tabella di
regioni in cui manca Napoli e compare Roma:

```python
regioni = pd.DataFrame({"citta": ["Milano", "Torino", "Roma"],
                        "regione": ["Lombardia", "Piemonte", "Lazio"]})

for how in ["inner", "left", "right", "outer"]:
    print(how, len(df.merge(regioni, on="citta", how=how)))
```

```text
inner 5
left 6
right 6
outer 7
```

Con `inner` scompare Dario, il cliente di Napoli, e restano 5 righe. Con `left`
Dario resta, con la regione pari a `NaN`, e le righe sono 6, una per cliente.
Con `right` entra Roma, con il nome del cliente pari a `NaN`, mentre Dario
scompare di nuovo: anche qui le righe sono 6. Con `outer` ci sono sia Dario sia
Roma, e le righe diventano 7.

Se un valore si ripete in entrambe le tabelle, le righe si moltiplicano: tre
righe di Milano incrociate con due righe di Milano ne producono sei. Per
intercettare questo caso, l'opzione `validate="many_to_one"` interrompe
l'incrocio quando la tabella di destra ha chiavi ripetute.

`````

## I valori mancanti

I dati reali sono quasi sempre incompleti: un campo non compilato, un sensore
spento, una risposta saltata. Pandas rappresenta i valori mancanti con `NaN`
(*Not a Number*), e questi valori non si possono ignorare. Le funzioni di
riassunto di Pandas saltano le caselle vuote, ma un calcolo eseguito casella
per casella (sommare due colonne, moltiplicare per un prezzo) propaga il valore
mancante: il risultato è vuoto nella stessa riga, e lo resta in ogni colonna
calcolata a partire da quella.

```{figure} ../figures/gestire-dati-mancanti.svg
:name: fig-dati-mancanti
:alt: "La stessa tabella di cinque righe e tre colonne (eta, acquisti, spesa), con due caselle vuote, gli acquisti della seconda riga e la spesa della terza, trattata in tre modi affiancati. Nel primo le due righe incomplete sono barrate: con loro se ne vanno 4 numeri buoni e restano tre righe su cinque. Nel secondo i due buchi sono riempiti con la media della loro colonna, 4,75 acquisti e 159,25 di spesa, uguale per chiunque. Nel terzo il valore si ricostruisce dalle altre colonne della stessa riga, e due frecce tratteggiate orizzontali entrano in ciascun buco partendo dalle celle che gli stanno accanto: chi ha fatto nove acquisti prende 347 di spesa invece di 159,25, e chi ha speso 240 prende 6,2 acquisti invece di 4,75. In fondo, la regola d'oro: il valore con cui si riempie si calcola solo sui dati con cui il modello impara."
:width: 100%

Tre modi di trattare la stessa casella vuota, su una tabella che accanto alla
spesa ha il numero di acquisti. Nessuno è neutro: il primo, per due caselle
mancanti, scarta anche quattro numeri validi; il secondo mette lo stesso valore
in ogni casella vuota, e la colonna si disperde meno di prima; il terzo stima
il valore dalle altre colonne della stessa riga, e a chi ha fatto nove acquisti
assegna 347 di spesa invece dei 159,25 della media.
```

I tre modi della {numref}`fig-dati-mancanti` trascurano un fatto: [una casella
vuota è essa stessa un'informazione]{.pt-matita}. Se il valore manca perché il
sensore era spento, ad esempio, la mancanza è casuale; se manca perché la
domanda era imbarazzante, il fatto stesso che manchi dice qualcosa, e riempire
la casella con la media cancella proprio quell'informazione.

`````{tab} Elementare

Davanti a una casella vuota hai due strade: puoi buttare via le righe
incomplete, oppure riempire le caselle vuote con un valore ragionevole, come la
media della colonna o la sua **mediana** (il valore che sta nel mezzo quando i
valori si mettono in fila):

```python
df.isna().sum()              # quanti buchi per colonna?
df.dropna()                  # elimina le righe con valori mancanti
df["eta"].fillna(df["eta"].median())   # riempi con la mediana
```

Quale delle due strade scegliere dipende da *perché* quel dato manca, e non
esiste una risposta valida in ogni caso. Anche la quantità di dati mancanti dà
un'indicazione, ma soltanto di massima: se manca il 2% dei dati, ad esempio,
scartare le righe costa poco, mentre se di una colonna manca il 40%, buttarla
via farebbe perdere informazione.

Riempire, d'altra parte, ha un limite: mettere lo stesso numero in molte
caselle vuote rende i dati più uniformi della realtà. Se in una classe si
assegna agli assenti di un compito il voto medio dei presenti, la media della
classe non cambia, ma i voti sembrano più simili fra loro di quanto siano.

Il terzo pannello della {numref}`fig-dati-mancanti` mostra una strada più
raffinata: invece di mettere lo stesso valore in ogni casella vuota, si
*indovina* il valore mancante a partire dalle altre colonne della stessa riga.
Conoscendo l'età e la città di un cliente, ad esempio, si può stimare quanto
avrebbe speso. Il procedimento è più laborioso e richiede un modello; la
{doc}`sezione su overfitting e validazione
</MachineLearning/overfitting-validazione>` spiega in quale punto del lavoro
collocarlo.

Qualunque strada si scelga, resta una cautela, che dipende da come si
costruisce un modello. I dati si dividono in due gruppi: uno con
cui il modello impara (*training set*) e uno, tenuto da parte e mai guardato,
con cui alla fine lo si giudica (*test set*). È l'unico modo per sapere se il
modello ha imparato o se ha soltanto memorizzato gli esempi che gli abbiamo
dato.

Per questo anche la mediana con cui riempi le caselle vuote va calcolata
soltanto sul primo gruppo. Se la calcoli su tutti i dati, una piccola parte di
ciò che il modello dovrà indovinare gli è già passata sotto gli occhi, e il
voto d'esame diventa più alto di quanto il modello meriti. Questo errore si
chiama *data leakage*.

`````

`````{tab} Superiore

`NaN` rappresenta i valori mancanti nei `float`, e un solo `NaN` converte in
`float64` una colonna di interi, come si vede da `df.dtypes`. Le colonne di
date usano invece `NaT`, i dtype *nullable* di Pandas usano `pd.NA`, e il nuovo
dtype `str` di Pandas 3 continua a usare `nan`, così che `isna()` risponde come
sempre.

La strategia da adottare dipende dal **meccanismo di mancanza** (*missingness
mechanism*), cioè da ciò che determina la probabilità che un valore manchi. La
classificazione in tre casi, MCAR, MAR e MNAR, appartiene alla tradizione che
nasce con Rubin {cite}`rubin1976inference` e prende questa forma nei lavori
successivi. Nel caso MCAR (*missing completely at random*) la probabilità non
dipende né dai valori osservati né da quelli mancanti, come per un sensore che
salta qualche lettura per un guasto casuale. Nel caso MAR (*missing at
random*) dipende soltanto dai valori osservati; ad esempio, i sensori più
vecchi, di cui l'età è registrata, saltano più letture. Nel caso MNAR
(*missing not at random*) dipende dal valore mancante stesso, come quando chi
guadagna di più dichiara meno spesso il reddito.

Se i dati sono MCAR, è garantito che eliminare le righe incomplete non
introduca distorsioni (a costo di perdere informazione). In una regressione
l'eliminazione resta lecita anche quando la mancanza dipende soltanto dalle
covariate e non dalla risposta, purché il modello della risposta condizionato
alle covariate sia specificato correttamente. Con dati MAR l'eliminazione può
distorcere le stime, mentre l'imputazione multipla e i metodi di massima
verosimiglianza restano validi, se il modello è specificato bene. Con dati
MNAR, infine, servono ipotesi esplicite sul meccanismo, perché i dati da soli
non lo rivelano.

L'imputazione con la media o la mediana è semplice, ma comprime la varianza e
ignora le correlazioni tra le variabili. Alternative più fedeli sono
l'imputazione tramite un modello (ad esempio $k$-NN o regressione,
`sklearn.impute.KNNImputer`) e l'imputazione multipla. In ogni caso vale la
regola d'oro: qualsiasi imputazione va stimata soltanto sul training set e poi
applicata al test set, per non far trapelare informazione (*data leakage*).

`````

## Perché guardare i dati prima di modellare

Si potrebbe essere tentati di passare subito al modello, ma un esempio famoso
mostra perché sia una cattiva idea. Nel 1973 lo statistico Francis Anscombe
costruì quattro piccoli insiemi di dati, di undici punti ciascuno, scelti in
modo che le loro statistiche fossero quasi uguali: le medie e le
varianze di $x$ coincidono, le altre misure a meno di qualche millesimo.

Queste misure sono le stesse che si calcolano davanti a qualunque tabella
nuova, e si possono rifare in poche righe con i dati pubblicati da Anscombe nel
1973:

```python
import numpy as np

x = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5])
x4 = np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8])
y1 = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
y2 = [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]
y3 = [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]
y4 = [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]

print("      media x  var x  media y   var y       r   retta")
for nome, (a, b) in {"I": (x, y1), "II": (x, y2),
                     "III": (x, y3), "IV": (x4, y4)}.items():
    b = np.array(b)
    pendenza, intercetta = np.polyfit(a, b, 1)
    r = np.corrcoef(a, b)[0, 1]
    print(f"{nome:>3}  {a.mean():7.2f} {a.var(ddof=1):6.2f} "
          f"{b.mean():8.4f} {b.var(ddof=1):7.4f} {r:7.4f}   "
          f"y = {intercetta:.3f} + {pendenza:.3f} x")
```

```text
      media x  var x  media y   var y       r   retta
  I     9.00  11.00   7.5009  4.1273  0.8164   y = 3.000 + 0.500 x
 II     9.00  11.00   7.5009  4.1276  0.8162   y = 3.001 + 0.500 x
III     9.00  11.00   7.5000  4.1226  0.8163   y = 3.002 + 0.500 x
 IV     9.00  11.00   7.5009  4.1232  0.8165   y = 3.002 + 0.500 x
```

La **media** è il valore attorno a cui i numeri si dispongono, e si ottiene
sommandoli e dividendo la somma per il loro numero. Sull'asse orizzontale ($x$)
vale $9$ in tutti e quattro gli insiemi; su quello verticale ($y$) vale
$7{,}50$, e gli insiemi differiscono soltanto al quarto decimale.

La **varianza** misura la dispersione dei valori attorno alla media: è piccola
quando i valori stanno tutti vicino alla media, grande quando sono sparsi verso
i due estremi. Si calcola come la media dei quadrati delle distanze dalla media,
dividendo però per $n-1$ invece che per $n$. La correzione serve perché le
distanze si misurano da una media calcolata sugli stessi dati, e questo li fa
sembrare un po’ meno dispersi di quanto siano (è il `ddof=1` del codice).
Sull'asse orizzontale la varianza è identica nei quattro insiemi; su quello
verticale le quattro varianze differiscono al terzo decimale, una cifra oltre
quelle che di solito si guardano.

La **correlazione** (di Pearson) è un numero compreso fra $-1$ e $1$ che misura
quanto due grandezze crescono insieme lungo una retta. Vale $0$ quando non c'è
alcuna tendenza lineare, ma questo non esclude legami di altra forma, come i
quattro grafici mostreranno fra poco. Nei quattro insiemi vale $0{,}816$ fino
alla terza cifra decimale.

La **retta di regressione**, infine, è la retta che passa il più vicino
possibile a tutti i punti insieme, nel senso dei minimi quadrati: fra tutte le
rette, è quella che rende minima la somma dei quadrati delle distanze verticali
fra i punti e la retta. Nei quattro insiemi la retta è la stessa:

$$
\hat{y} = 3 + 0{,}5\,x .
$$

Il cappello sopra la $y$ indica il valore *previsto* dalla retta, che va
tenuto distinto dal valore misurato, ed è sulla differenza fra i due che si
valuta ogni modello supervisionato.

Per fissare le idee consideriamo il primo insieme. Dove $x$ vale $10$ la retta
prevede $\hat{y} = 3 + 0{,}5 \cdot 10 = 8$, mentre il punto misurato per quella
$x$ vale $8{,}04$. La differenza fra i due valori, qui di quattro centesimi, è
l’**errore** su quel punto, cioè la quantità che ogni modello cercherà di
rendere piccola.

Costruire quattro insiemi di dati che coincidono su tutte e quattro queste
misure richiede un lavoro di precisione, ed è il lavoro che ha fatto Anscombe
{cite}`anscombe1973graphs`: a giudicarli dai numeri, i quattro insiemi sono
indistinguibili. Basta però disegnarli ({numref}`fig-anscombe`) per
scoprire che raccontano quattro storie completamente diverse.

```{figure} ../figures/quartetto-anscombe.svg
:name: fig-anscombe
:alt: "Quattro grafici a dispersione con la stessa retta di regressione ma nubi di punti molto diverse: una relazione lineare, una curva, una lineare con un valore anomalo, e una con i punti allineati verticalmente più un punto isolato."
:width: 90%

Il quartetto di Anscombe: quattro insiemi di dati con le stesse statistiche, a
meno di qualche millesimo, e la stessa retta di regressione. Solo il grafico
rivela che non hanno nulla in comune.
```

Nel primo insieme la relazione è lineare; nel secondo i punti seguono una
curva, che una retta descrive male; nel terzo i punti stanno su una retta,
tranne un solo valore anomalo (un *outlier*) che sposta la retta di
regressione; nel quarto stanno tutti su una verticale, tranne uno che da solo
determina la pendenza. Nessuna di queste situazioni emerge dai numeri
riassuntivi: [solo l'occhio le coglie]{.pt-matita}.

## Matplotlib: tre grafici per guardare i dati

I dati si disegnano con Matplotlib. Per l'esplorazione iniziale bastano tre
grafici: il **grafico a dispersione** (*scatter plot*) per due variabili,
l’**istogramma** per la distribuzione di una variabile, il **grafico a linee**
per un andamento nel tempo. La parola «variabile» ha qui il significato che ha
in statistica, e non quello di Python: è una grandezza misurata, cioè una
colonna della tabella.

```{figure} ../figures/matplotlib-anatomia-figura.svg
:name: fig-anatomia-figura
:alt: "Un grafico Matplotlib annotato con i nomi delle sue parti. Il grafico disegna il fatturato dei primi sei mesi, da gennaio a giugno, con una linea che sale, scende a marzo e risale fino a maggio. Un riquadro tratteggiato che racchiude tutto è la Figure, cioè il foglio; il riquadro pieno delimitato dai due assi sono gli Axes, cioè l'area di disegno. Cinque didascalie collegate da tratteggi indicano il titolo (ax.set_title), la legenda (ax.legend), la linea dei dati (ax.plot), le tacche degli assi con i loro numeri, e le etichette degli assi (ax.set_xlabel e ax.set_ylabel). In fondo: una Figure può contenere più Axes, e quasi tutti i metodi appartengono agli Axes."
:width: 96%

Le parti di un grafico con i loro nomi, sull'esempio del fatturato dei primi
sei mesi. La distinzione che serve subito è quella fra la Figure, cioè il
foglio, e gli Axes, cioè il riquadro in cui si disegna: quasi tutti i metodi
appartengono agli Axes.
```

I nomi della {numref}`fig-anatomia-figura` vanno imparati prima di scrivere il
primo grafico, perché la documentazione di Matplotlib li dà per noti. Un errore
tipico dei primi tempi è chiamare un metodo sulla Figure anziché sugli Axes, e
diventa evidente non appena si capisce che sono due oggetti distinti.

Nelle righe della forma `plt.qualcosa` la Figure e gli Axes non compaiono, e la
scelta è voluta: quelle funzioni lavorano sulla figura *corrente*, cioè quella
aperta in quel momento, e per un grafico veloce questo va benissimo. Quando
però i grafici diventano due o più, o quando li si vuole affiancare, si assegna
un nome ai due oggetti e si chiamano i metodi su `ax`.

```python
import matplotlib.pyplot as plt
import numpy as np

mesi = ["gen", "feb", "mar", "apr", "mag", "giu"]
fatturato = [12_000, 13_500, 11_800, 15_200, 16_400, 15_900]

plt.scatter(df["eta"], df["spesa"])   # relazione tra due variabili
plt.xlabel("età")
plt.ylabel("spesa")
plt.show()                            # mostra quello che c'è sul foglio

# per un istogramma servono molti valori: con i sei della tabella si vedrebbero
# sei stecchi e nessuna forma, quindi qui ne fabbrichiamo trecento finti
spese = np.random.default_rng(0).normal(120, 30, size=300)
plt.figure()                          # foglio nuovo, o si disegna sul primo
plt.hist(spese, bins=20)              # distribuzione: 20 barre ("bins")
plt.show()

plt.figure()
plt.plot(mesi, fatturato)             # andamento nel tempo
plt.show()
```

`plt.figure()` e `plt.show()` hanno compiti diversi. `plt.figure()` apre un
foglio nuovo. In questo esempio non sarebbe indispensabile, perché in uno
script `plt.show()` chiude i fogli che ha appena mostrato; serve però ogni
volta che si preparano più grafici prima di mostrarli, altrimenti i disegni
finiscono tutti sullo stesso foglio.

`plt.show()` mostra i fogli aperti: in uno script fa comparire la finestra,
mentre in un notebook la cella mostra il grafico da sola. La riga si scrive
comunque, sia per abitudine sia perché in un file `.py`, senza di essa, non si
vedrebbe niente.

I **bins** dell'istogramma sono le barre, cioè gli intervalli in cui si divide
l'insieme dei valori. Il loro numero cambia il disegno, ed è bene provare due o
tre valori diversi: con troppo poche barre la forma della distribuzione non si
vede, con troppe si frammenta.

Resta la forma in cui la Figure e gli Axes hanno un nome, quella che troverai
nella documentazione e nel codice scritto da altri. Fa lo stesso lavoro delle
quattro righe dello scatter:

```python
fig, ax = plt.subplots()          # il foglio e il riquadro, ciascuno col suo nome
                                  # (una chiamata, due cose: la funzione le
                                  # restituisce in coppia, e i due nomi a
                                  # sinistra se le prendono in ordine)
ax.scatter(df["eta"], df["spesa"])
ax.set_xlabel("età")              # sugli Axes i metodi si chiamano set_qualcosa
ax.set_ylabel("spesa")
plt.show()
```

Il grafico a dispersione rivela relazioni e valori anomali; l'istogramma
mostra se la distribuzione di una variabile è simmetrica, asimmetrica o
bimodale (con due "gobbe" invece di una). Sono tutte cose che una media, da
sola, nasconde.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il DataFrame è il foglio di calcolo programmabile di Pandas: ogni colonna
  contiene di norma valori di un solo tipo, e tutte le colonne condividono le
  stesse etichette di riga.
- Il lavoro segue sempre lo stesso ordine: carichi i dati (`read_csv`), li
  guardi (`head`, `info`, `describe`), li filtri con il colino di una
  condizione e aggiungi colonne calcolate, li raggruppi (`groupby`) per
  ottenere un riassunto per categoria.
- Il colino restituisce una copia. Per cambiare i valori nella tabella vera si
  usa `.loc`, e fra le sue quadre si scrive prima la condizione sulle righe e
  poi il nome della colonna: `df.loc[df["eta"] > 30, "spesa"] = 0`. Se non lo
  usi, il programma non si ferma, e la modifica finisce nella ciotola invece
  che nella pentola.
- Una casella vuota (`NaN`) è essa stessa un'informazione: prima di scartarla o
  di riempirla, chiediti *perché* manca. Se la riempi con un valore ricavato
  dai dati, quel valore va calcolato soltanto sui dati con cui il modello
  impara, mai su quelli con cui lo si giudica: altrimenti è come lasciar
  copiare il modello durante l'esame.
- Per guardare i dati bastano tre grafici: il grafico a dispersione per due
  grandezze insieme, l’istogramma per la forma di una sola, il grafico a linee
  per un andamento nel tempo. Il foglio (`Figure`) e il riquadro in cui si
  disegna (`Axes`) sono due oggetti distinti, e quasi tutti i metodi
  appartengono al secondo: confonderli è un errore frequente dei primi tempi.
- Guarda i dati prima di costruire un modello: il quartetto di Anscombe mostra
  che quattro insiemi di dati con gli stessi numeri riassuntivi, a meno di
  qualche millesimo, possono essere completamente diversi, e che a vederlo è
  l'occhio, non la media.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il DataFrame è la tabella programmabile di Pandas: colonne (`Series`)
  tipizzate, allineate su un indice etichettato.
- Il flusso tipico è carica (`read_csv`) → ispeziona (`head`, `info`,
  `describe`) → filtra e trasforma (maschere booleane, nuove colonne) →
  aggrega (`groupby`).
- Per leggere va bene qualunque forma, per scrivere si usa `.loc`:
  `df[maschera]["col"] = 0` assegna a una copia, e Pandas 3 lo segnala con un
  `ChainedAssignmentError` che, malgrado il nome, è un avviso e lascia
  proseguire il programma.
- I valori mancanti (`NaN`) vanno gestiti secondo il meccanismo di mancanza
  (MCAR, MAR, MNAR), imputando solo sul training set per evitare *data leakage*.
- Matplotlib: `scatter`, `hist` e `plot` per l'esplorazione, e la coppia
  `Figure`/`Axes` come modello a oggetti (`fig, ax = plt.subplots()`), che è la
  forma da preferire appena i grafici sono più d'uno.
- Visualizza prima di modellare: il quartetto di Anscombe mostra che
  statistiche che coincidono a meno di qualche millesimo possono nascondere
  dati radicalmente diversi.
```

`````

A questo punto i numeri stanno in un array di NumPy e le tabelle in un
DataFrame di Pandas, e prima di fidarsi dei dati li si guarda in un grafico. Il
{doc}`capitolo di matematica </Matematica/overview>` dà a questi stessi oggetti
il loro nome matematico: una lista di numeri diventa un vettore, una tabella
diventa una matrice, e la domanda «questa media dice la verità?» diventa una
domanda di statistica.
