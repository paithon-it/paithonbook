---
titolo_ricerca: "Pipeline di dati: versionare, validare, collaudare"
descrizione: "Perché in un sistema di machine learning i dati contano quanto il
  codice: versionamento, pipeline, feature store, training-serving skew e
  validazione."
---
# I dati contano quanto il programma

Apri il registro delle modifiche di un sistema che riconosce le frodi con la
carta di credito, mentre è in funzione e serve clienti veri. Il registro è
quello di `git`, il programma con cui chi sviluppa software conserva la storia
del proprio codice: ogni modifica vi viene annotata con la sua data e la sua
motivazione, e ciascuna di queste annotazioni si chiama *commit*. Il codice del
modello cambia pochissimo: qualche riga nuova al mese, una libreria aggiornata,
un iperparametro ritoccato. Guarda ora i dati che quel codice riceve: milioni
di transazioni ogni giorno, mai due uguali, con negozi nuovi, importi nuovi e
truffe che il giorno prima non esistevano.

Il codice somiglia a una strada, e i dati al traffico che la percorre. Nel
software tradizionale a cambiare è la strada, ed è la strada che si
conserva versione per versione, si controlla e si sorveglia. Nel machine
learning la strada resta quasi ferma, e a cambiare di continuo è il traffico.

Da questa asimmetria nasce un'idea che negli ultimi anni ha preso un nome,
**data-centric AI**, resa popolare da Andrew Ng intorno al 2021. Per un
decennio si sono perfezionate le architetture dei modelli per guadagnare un
decimale di accuratezza su un *benchmark*, cioè su una prova standard con cui i
modelli si confrontano, come un compito in classe uguale per tutti. La tesi
della data-centric AI è che in molti sistemi reali il guadagno maggiore venga
dal migliorare i *dati* più che l'architettura: etichette più coerenti, esempi
più rappresentativi, meno rumore. L'argomento più concreto a suo favore sono
gli errori di etichetta, che si trovano perfino negli insiemi di prova dei
benchmark più usati: in dieci di questi benchmark, in media, almeno il 3,3%
degli esempi ha l'etichetta sbagliata {cite}`northcutt2021pervasive`.

Se è così, [i dati non possono restare un allegato del codice]{.pt-matita}:
vanno trattati come il codice, cioè versionati, testati e sorvegliati con la
stessa disciplina. Nella sezione {doc}`Dal notebook alla produzione
</MLOps/dal-notebook-alla-produzione>` si è visto che per ritrovare un
risultato gli artefatti da conservare sono tre: il codice, i dati e il modello.
Dei tre, i dati sono il più grande e il più trascurato, e arrivano al modello
attraverso un'infrastruttura propria, la *pipeline* dei dati
{cite}`huyen2022designing`.

## Versionare i dati

Se non sai *quali* dati hanno prodotto un modello, non puoi riprodurlo, non
puoi capire perché una sua predizione è quella che è, e non puoi tornare alla
versione precedente quando un nuovo addestramento peggiora i risultati. Per il
codice, `git` conserva ogni versione da decenni; con i dati, però, non funziona,
per il motivo spiegato nell’{doc}`introduzione al capitolo </MLOps/overview>`.
Una raccolta di dati (un dataset) è enorme e non è fatta di righe di testo da
confrontare, e caricare dieci gigabyte di immagini nello stesso archivio del
codice appesantisce il progetto fino a renderlo inservibile. Per i dati serve
quindi uno strumento diverso, che svolga la stessa funzione.

`````{tab} Elementare

La cronologia di un documento condiviso, come un Google Doc o una pagina di
Wikipedia, permette di vedere com'era il documento martedì scorso, di sapere
chi ha cambiato che cosa e di recuperare un paragrafo cancellato per sbaglio.
Versionare i dati vuol dire fare la stessa cosa con una tabella o con una
cartella di immagini: a ogni versione del dataset si attacca un cartellino con
un codice, e chiunque citi quel codice ritrova *esattamente* quei dati, e non
una loro versione simile.

Per farlo senza duplicare enormi quantità di file si usa un'impronta digitale.
L'intero dataset passa in un tritatutto che ne ricava un codice corto, di poche
decine di caratteri, con una proprietà preziosa: se cambi anche un solo pixel
il codice cambia del tutto, mentre se il dataset è identico anche il codice è
identico. Così, invece di conservare cento copie dei dati dentro il progetto,
conservi soltanto i cartellini, e i dati veri stanno una volta sola in un
magazzino separato. Il progetto chiede «i dati con il cartellino `a3f8…`», e
il magazzino li consegna. Quando arrivano, li passi di nuovo nel tritatutto:
se il codice che ne esce è quello scritto sul cartellino, durante il trasporto
non si è rotto niente.

Nel magazzino nessun dato si corregge sul posto: [chi cambia i dati ne
deposita una versione nuova, con un cartellino nuovo, e la vecchia resta
dov'era]{.pt-matita}. In questo modo chi riprende un lavoro di sei mesi prima
ritrova i dati che quel lavoro aveva usato. Sul modello finito, infine, si
annotano i cartellini da cui è nato, quelli dei dati e quello del programma.
Mesi dopo, quando qualcuno chiede da dove viene una certa risposta, si risale
lungo i cartellini fino al dato di partenza.

`````

`````{tab} Superiore

L'impronta di un dato è un **hash crittografico** del suo contenuto, ad esempio
SHA-256: una funzione deterministica, sensibile a ogni singolo bit, che associa
a una sequenza arbitraria di byte una stringa di lunghezza fissa. Su questa
funzione si fonda il **content-addressable storage**, in cui l'indirizzo di un
dato *è* l'hash del suo contenuto, e non un percorso o un nome scelto a mano.
Ne discendono tre proprietà. La prima è l'immutabilità: [un dato non si
modifica «sul posto», ma se ne scrive una nuova versione con un nuovo
indirizzo]{.pt-matita}, mentre le versioni precedenti restano raggiungibili, e
i dati di un esperimento passato non possono più cambiare. La seconda è la
deduplicazione: file identici hanno lo stesso hash e occupano spazio una volta
sola. La terza è l'integrità: ricalcolando l'hash si verifica che il dato non
si sia corrotto durante il trasferimento.

Nel repository, allora, si versiona soltanto un *puntatore*, cioè un piccolo
file di testo che contiene l'hash e l'indirizzo dell'archivio remoto, mentre
l'artefatto vero si trova in un *object store*: un archivio di rete che
conserva blocchi di byte e li restituisce a chi ne conosce la chiave. Esistono
strumenti che applicano questo schema su scala industriale, ma non aggiungono
nulla al concetto, che è lo stesso meccanismo con cui `git` identifica i
propri oggetti.

Sopra i puntatori si costruisce infine il **lineage** (la *provenienza*), cioè
il grafo che lega ogni modello alla versione esatta dei dati e del codice che
lo hanno generato. Il lineage permette, anche a distanza di mesi, di
rispondere alla domanda più temuta in un audit («da dove viene questa
predizione?») risalendo la catena fino al singolo dato grezzo.

`````

## Le pipeline di dati

Un dataset pronto per l'addestramento è il prodotto finale di una catena di
trasformazioni. Prima si estrae il dato grezzo, cioè il dato così come arriva
dal mondo, da una o più sorgenti (un archivio, un flusso di eventi, dei file).
Poi lo si pulisce, eliminando i doppioni e sistemando le caselle vuote e i
formati incoerenti. Dal dato pulito si costruiscono le **feature**, cioè le
poche grandezze che il modello riceve al posto del dato grezzo, ad esempio «la
spesa media dell'ultimo mese» o «quante volte ha comprato di notte». Solo alla
fine si addestra il modello. Questa catena è la **pipeline** dell’anello MLOps:
il dato entra da un capo, attraversa una stazione dopo l'altra ed esce pronto
dall'altro. Ciascuno di questi passaggi si scrive con gli strumenti per le
tabelle già visti in {doc}`Pandas e Matplotlib </Python/pandas-matplotlib>`.

La differenza fra una pipeline e una raccolta di script, però, è organizzativa
prima che tecnica: alla catena si chiedono due proprietà. La prima è che sia
riproducibile: rieseguendola sugli stessi dati grezzi si deve ottenere
esattamente lo stesso dataset. La seconda è che sia orchestrata: l'ordine dei
passaggi è scritto una volta per tutte in un file, e a eseguirli in quell'ordine
è un programma, non una persona che li lancia a mano da un notebook e ogni
tanto ne salta uno.

```{figure} ../figures/feature-engineering.svg
:name: fig-feature-engineering
:alt: "Catena in tre blocchi: i dati grezzi entrano nel blocco di feature engineering, che li trasforma nelle variabili con cui il modello lavora, e solo queste ultime raggiungono il modello. Il modello non vede mai i dati grezzi."
:width: 90%

Il modello non vede i dati grezzi, vede soltanto le feature. Ciò che si decide
nel blocco centrale stabilisce il mondo in cui il modello dovrà
lavorare.
```

La freccia a senso unico della {numref}`fig-feature-engineering` indica che il
modello conosce il mondo soltanto attraverso il blocco centrale, e che nessun
dato lo scavalca. Ne segue che [quel blocco va conservato versione per
versione, come il programma]{.pt-matita}. Se cambia il modo in cui si
costruisce una feature, il modello addestrato prima del cambiamento e quello
addestrato dopo non guardano più la stessa cosa, e confrontare i loro
punteggi è come confrontare i tempi di due corse su piste di lunghezza
diversa. Per le reti che imparano da sole le proprie rappresentazioni, come
quelle per le immagini o per il testo, il blocco centrale si riduce alla
normalizzazione o alla divisione in token. Anche in questo caso, però, resta
una trasformazione, e va conservata insieme al modello.

`````{tab} Elementare

Il latte che arriva in bottiglia ha attraversato una filiera: la cisterna lo
raccoglie dalle stalle, il laboratorio ne analizza un campione, la
pastorizzazione lo mantiene alla temperatura giusta per il tempo giusto, e solo
alla fine il latte viene imbottigliato. Nessuno di questi passaggi si può
saltare, e il loro ordine non si può cambiare. Se il campione si analizzasse
alla fine, ci si accorgerebbe di un carico avariato quando è già nelle
bottiglie di tutti; analizzato all'inizio, invece, quel carico si scarta prima
che vada avanti nella filiera. Una pipeline di dati funziona allo stesso modo:
è una serie di passaggi collegati, ognuno con il suo compito e il suo
controllo, che trasformano il dato grezzo in dato pronto senza che qualcuno
debba intervenire a mano ogni volta.

Ciascun passaggio si svolge in un reparto, e a far partire i reparti non è una
persona che ricorda l'ordine a memoria, ma un quadro comandi. Il quadro sa che
l'analisi viene prima della pastorizzazione, fa lavorare insieme i reparti che
non si intralciano e, se una macchina si blocca, la fa ripartire. Ogni reparto
deposita il suo prodotto in una vasca con la data scritta sopra, e se lo stesso
latte ripassa nello stesso reparto ne esce sempre lo stesso latte. Per questo,
quando cambia soltanto l'etichetta delle bottiglie, si riparte dalla vasca del
latte pastorizzato invece che dalle stalle.

Il pericolo da evitare ha un nome pittoresco, **pipeline jungle**, cioè
«giungla di tubature». Qualcuno aggiunge di fretta uno script per sistemare un
caso particolare, poi un altro sopra il primo per rimediare a un nuovo
problema, e mesi dopo nessuno capisce più quale tubo alimenta quale, né che
cosa succede se ne tocchi uno. Il rimedio non dipende da uno strumento
particolare: è una disciplina, che vuole passaggi piccoli e dichiarati e
nessuna trasformazione «a mano» che non lasci traccia.

`````

`````{tab} Superiore

Formalmente una pipeline è un **DAG** (*directed acyclic graph*, grafo
orientato aciclico): i nodi sono trasformazioni, gli archi le dipendenze fra i
dati. L'assenza di cicli garantisce che esista un ordine di esecuzione valido,
e di solito ne esiste più d'uno: per questo alcuni stadi possono essere
eseguiti in parallelo.

Due proprietà rendono la pipeline governabile. La prima è l’**idempotenza**:
rieseguire uno stadio già eseguito lascia il risultato invariato, invece di
accumulare effetti collaterali, ed è la condizione che permette di ripartire da
metà catena dopo un errore. In simboli, detto $A$ lo stato dell'archivio e
$\Phi(A)$ lo stato che lo stadio lascia dopo un'esecuzione,
$\Phi(\Phi(A)) = \Phi(A)$. La proprietà si ottiene facendo scrivere a ogni
stadio il proprio risultato sotto una chiave determinata dall'ingresso (la
partizione del giorno, l'impronta dei dati), in modo che il risultato nuovo
sostituisca quello precedente invece di accodarsi a esso.

La seconda proprietà è la **materializzazione versionata** degli stadi
intermedi, che conserva i loro risultati così che un cambiamento a valle non
obblighi a ricalcolare tutto da capo. Il programma che coordina il tutto si
chiama **orchestratore**: decide in quale ordine eseguire gli stadi (un
ordinamento topologico del DAG, che costa $O(V + E)$ con $V$ stadi ed $E$
dipendenze), quali possono procedere in parallelo e quali ritentare quando
falliscono. Come per il versionamento, però, lo strumento è secondario
rispetto al principio. Automatizzare l'intera catena, dal dato grezzo al
modello valutato, con un comando solo è il cuore della *Continuous Delivery
for Machine Learning* {cite}`sato2019continuous`: finché una parte della
pipeline resta una procedura manuale, l'intero sistema non è né riproducibile
né rilasciabile in modo affidabile.

`````

### In che formato stanno i dati, e perché conta

Fin dall'inizio si deve decidere in quale formato i dati vengono scritti su
disco fra uno stadio e il successivo. La scelta più comune è il **CSV**, il
modo più semplice di scrivere una tabella in un file di testo: ogni riga della
tabella occupa una riga del file, e all'interno di ogni riga i valori sono
separati da una virgola. È il formato che un foglio di calcolo produce quando
gli si chiede di esportare i dati. Per le tabelle che passano da uno stadio
all'altro, però, è una scelta povera: non conserva i tipi delle colonne, va
letto per intero anche quando servono poche colonne, e occupa molto più spazio
del necessario.

`````{tab} Elementare

Un archivio con ottanta informazioni per ogni cliente, e un milione di
clienti, si può conservare in due modi. Il primo è **per riga**: una scheda per
ogni cliente, con tutte le sue ottanta voci una dopo l'altra. È il modo del
CSV, ed è comodo quando ti serve la scheda completa di un cliente. Il secondo è
**per colonna**: un elenco con le età di tutti i clienti, poi un elenco con
tutte le città, e così via.

Quale dei due convenga dipende dall'uso, e [per addestrare un modello l'uso è
quasi sempre lo stesso: leggere poche colonne, poniamo tre su ottanta, per
tutti i clienti]{.pt-matita}. Con l'archivio per riga devi attraversare
l'intero milione di schede e scartare il $96\%$ di ciò che leggi (77 voci
buttate ogni 80), perché il disco consegna blocchi interi e le tre voci che ti
servono sono sparse dentro ogni scheda. Con l'archivio per colonna, invece, i
tre elenchi che ti servono sono già raccolti ciascuno in un punto: li prendi,
e il resto non lo tocchi nemmeno.

Ogni elenco, inoltre, è diviso in cassetti, e fuori da ogni cassetto sono
scritti il valore più piccolo e il più grande che contiene. Chi cerca le spese
sopra i mille euro salta senza aprirli i cassetti che arrivano al massimo a
cento.

Tenere vicini i valori della stessa natura fa risparmiare anche spazio. Nella
colonna delle città «Milano» compare migliaia di volte: allora «Milano» si
scrive una volta sola, e ogni volta che ricompare si scrive al suo posto un
numerino che rimanda a quella prima scrittura. Nella scheda per riga, invece,
ogni valore è circondato da valori di natura diversa, e non ci sono ripetizioni
da riconoscere.

Questo risparmio, però, vale solo per i valori che si ripetono. Nella colonna
degli orari, che crescono di pochi secondi alla volta, due orari uguali non
compaiono quasi mai. Lì converrebbe un altro accorgimento: scrivere per intero
il primo orario e poi, per ciascuno dei successivi, soltanto di quanti secondi
è più avanti del precedente, cioè un numerino piccolo. Più quei salti sono
regolari, più spazio si risparmia. Il formato è capace di farlo, ma non lo fa
da solo: bisogna chiederglielo.

Il formato per colonna più usato si chiama **Parquet**, e conserva anche il
tipo di ogni colonna. Il CSV non lo conserva: per lui ogni valore è testo, e
il programma che lo legge deve indovinare il tipo. Così un codice postale che
comincia per zero diventa un numero e perde lo zero.

C'è infine **Arrow**, che non riguarda il disco ma la memoria, cioè il tavolo
su cui i dati vengono disposti mentre ci si lavora. In memoria ogni programma
dispone i dati a modo suo, e per passare una tabella a un altro programma
bisogna riscriverla tutta. Arrow è un accordo per disporli tutti nello stesso
modo, e così, quando i due programmi stanno sullo stesso computer, il passaggio
non costa quasi più niente.

`````

`````{tab} Superiore

Un formato orientato alle righe (CSV, JSON Lines, Avro) memorizza i record uno
dopo l'altro, mentre un formato orientato alle colonne (Parquet, ORC)
memorizza insieme tutti i valori di una stessa colonna. In un carico di lavoro
analitico questa differenza produce tre effetti.

Il primo effetto è il **projection pushdown**: [leggere $k$ colonne su $d$ ha
un costo proporzionale a $k$ e non a $d$]{.pt-matita}, perché le altre colonne
non vengono nemmeno lette dal disco. Nei carichi di ML, dove si leggono poche
colonne di tabelle che ne hanno molte, è il vantaggio che pesa di più.

Il secondo effetto è la **compressione**. All'interno di una colonna i valori
sono omogenei per tipo, e spesso anche per contenuto, e questo consente
codifiche specializzate prima ancora della compressione generica: il dizionario
per le categorie a bassa cardinalità, il run-length per i valori ripetuti, la
delta per i timestamp. Rispetto al CSV equivalente il file diventa alcune volte
più piccolo, e con le impostazioni di serie il fattore dipende soprattutto
dalla codifica a dizionario. Per misurarlo si confrontano il CSV e il Parquet
di tabelle di duecentomila righe, scritti con le impostazioni di serie di
Pandas e PyArrow; queste non usano la *delta encoding* (memorizzare la
differenza fra un valore e il precedente), che va richiesta esplicitamente,
colonna per colonna.

```python
import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

rng = np.random.default_rng(0)
n = 200_000
citta = np.array(["Milano", "Roma", "Napoli", "Torino", "Bari", "Genova"])


def rapporto(tabella, delta=False):
    """Quante volte il Parquet è più piccolo del CSV della stessa tabella."""
    byte_csv = len(tabella.to_csv(index=False).encode())
    buf = io.BytesIO()
    if delta:  # la delta si chiede colonna per colonna, e senza dizionario
        codifica = {c: "DELTA_BINARY_PACKED" for c in tabella}
        pq.write_table(pa.Table.from_pandas(tabella, preserve_index=False), buf,
                       use_dictionary=False, column_encoding=codifica)
    else:      # le impostazioni di serie
        tabella.to_parquet(buf, index=False)
    return byte_csv / len(buf.getvalue())


categorie = pd.DataFrame({f"c{i}": rng.choice(citta, n) for i in range(6)})
numeri = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(6)})
print(f"sei colonne di città:            {rapporto(categorie):5.1f}")
print(f"sei colonne di numeri casuali:   {rapporto(numeri):5.1f}")
for k in (2, 4):
    mista = pd.concat([categorie.iloc[:, :k], numeri.iloc[:, k:]], axis=1)
    print(f"mista, {k} colonne di città su 6:  {rapporto(mista):5.1f}")

# istanti al microsecondo, che crescono di qualche secondo alla volta
for passo in (3, 60):
    salti = rng.integers(1, passo + 1, size=(n, 6))
    secondi = 1_700_000_000 + np.cumsum(salti, axis=0)
    istanti = pd.DataFrame({f"t{i}": pd.to_datetime(secondi[:, i], unit="s")
                            .astype("datetime64[us]") for i in range(6)})
    print(f"istanti a passi di 1-{passo} s: di serie {rapporto(istanti):.1f}, "
          f"con la delta {rapporto(istanti, delta=True):.1f}")
```

```text
sei colonne di città:             16.6
sei colonne di numeri casuali:     2.1
mista, 2 colonne di città su 6:    2.4
mista, 4 colonne di città su 6:    3.2
istanti a passi di 1-3 s: di serie 2.7, con la delta 22.8
istanti a passi di 1-60 s: di serie 2.5, con la delta 8.1
```

Sei colonne di categorie con sei valori distinti (nomi di città) occupano un
file 16,6 volte più piccolo del CSV, perché il dizionario sostituisce ogni
stringa con un indice di pochi bit, e il rapporto dipende dalla lunghezza
delle stringhe. Con sei colonne di numeri casuali con la virgola il rapporto
scende a poco più di due: lì non ci sono regolarità da sfruttare, e resta
soltanto il risparmio della rappresentazione binaria. Una tabella mista, come
quelle su cui di solito si addestra un modello, sta in mezzo, fra 2,4 e 3,2 a
seconda di quante colonne siano categoriche. Questi valori sono ordini di
grandezza e non costanti: cambiano con le stringhe, con la distribuzione dei
valori e con la versione della libreria.

Le colonne ordinate, da cui ci si aspetterebbe la compressione migliore,
restano invece indietro, perché la codifica adatta a loro, la delta, non è
quella che la libreria sceglie da sola. Su una colonna di istanti che crescono
di pochi secondi alla volta l'impostazione di serie resta sotto il tre (2,7 e
2,5 nelle due prove): il dizionario, su valori quasi tutti diversi, non ha
niente da riusare. Chiedendo esplicitamente la delta il rapporto sale a 22,8
quando i salti stanno fra uno e tre secondi, e a 8,1 quando arrivano fino a
un minuto. Il guadagno dipende dalla regolarità dei salti per due ragioni: in
ogni gruppo di valori consecutivi tutte le differenze si scrivono con i bit
che servono alla più larga del gruppo, e quando i salti assumono pochi valori
la compressione generica applicata dopo la codifica trova molte ripetizioni
fra le differenze. Il caso va ricordato ogni volta che si
afferma che cosa fa uno strumento «di serie»: qui le impostazioni di serie
producono un file da poco più di tre a più di otto volte più grande di quello
che si ottiene con la delta.

Il terzo effetto è il **predicate pushdown**. Per ogni gruppo di righe, Parquet
memorizza le statistiche di ciascuna colonna (minimo, massimo, conteggio dei
nulli), e quindi un filtro come `data > 2026-01-01` può saltare interi blocchi
senza decomprimerli.

A questi tre effetti si aggiunge uno schema con i tipi, che il CSV per sua
natura non ha. Un CSV è testo, e ogni programma che lo legge deve ricostruire i
tipi per via euristica: da qui nasce un'intera classe di bug silenziosi, come
l'identificativo con gli zeri iniziali letto come intero, la data interpretata
secondo la convenzione locale, la stringa `"NA"` (la sigla della Namibia, ad
esempio) letta come valore mancante.

**Apache Arrow** risolve un problema diverso dai precedenti: è una specifica di
rappresentazione in memoria, colonnare e indipendente dal linguaggio. Il suo
vantaggio è che elimina la serializzazione ai confini: due processi, o due
librerie scritte in linguaggi diversi, che usano entrambi Arrow si scambiano
una tabella senza convertirla e, se condividono la memoria, anche senza
copiarla. Per questo lo stesso formato si trova alla base di motori che non si
somigliano affatto, e anche del tipo stringa di Pandas. Dalla versione 3.0 le
colonne di testo di Pandas hanno un tipo dedicato, `str`, che si appoggia ad
Arrow quando PyArrow è installato. A differenza del vecchio `object` di NumPy,
che accetta qualunque oggetto Python, il nuovo tipo contiene soltanto stringhe,
ed è ormai il tipo predefinito per il testo, non un'opzione da attivare.

In pratica, si usa il CSV per scambiare dati con una persona, Parquet per tutto
il resto, e Arrow quando una tabella attraversa un confine fra processi o fra
linguaggi.

`````

## Il feature store

Fra i passaggi della pipeline, la costruzione delle feature pone un problema
particolare. Una stessa feature, come «spesa media dell'utente negli ultimi 30
giorni» o «numero di transazioni nell'ultima ora», serve a più modelli, e va
calcolata in *due momenti diversi*: una prima volta mentre il modello impara,
su grandi quantità di dati passati, e una seconda volta mentre il modello
risponde, su un singolo caso appena arrivato. Se i due calcoli differiscono
anche di poco, il modello in funzione riceve qualcosa di diverso da ciò su cui
ha imparato.

[Il rimedio è un archivio unico delle feature, in cui ciascuna è definita una
volta sola]{.pt-matita}, e da cui la prendono sia l'addestramento sia il
servizio che risponde. Questo archivio si chiama **feature store**
{cite}`huyen2022designing`.

`````{tab} Elementare

In una cucina con venti cuochi, se ognuno prepara il soffritto a modo suo,
ogni piatto esce leggermente diverso e nessuno sa più perché. La soluzione è
una **dispensa comune**: il soffritto lo prepara un solo reparto, sempre con la
stessa ricetta, e tutti i cuochi lo prendono già pronto dalla dispensa. Così
il piatto di oggi è identico a quello di ieri, e un cuoco appena arrivato non
deve reinventare nulla.

Il feature store è quella dispensa, e ha due parti. In cantina c'è tutto lo
storico, in barattoli che portano ciascuno la sua data: da lì si prende in
abbondanza per far imparare un modello. Sul banco, a portata di mano, c'è
soltanto il barattolo di oggi, perché chi è ai fornelli con il cliente che
aspetta non ha il tempo di scendere in cantina. La ricetta però è una sola, e
con la stessa ricetta si riempiono i barattoli della cantina e quello del
banco.

Il barattolo, inoltre, dev'essere quello del giorno giusto. Per rifare il
piatto di un martedì di tre mesi fa serve il soffritto di quel martedì: chi usa
quello di oggi ottiene un piatto migliore di quello uscito allora, perché ci ha
messo dentro qualcosa che quel giorno non c'era ancora. Assaggia, conclude che
la ricetta è ottima, e quando il piatto va in servizio scopre che non lo è. Il
giorno che conta, poi, è quello in cui il barattolo è arrivato sul banco, e non
quello scritto sull'etichetta: un soffritto cotto il lunedì sera porta la data
del lunedì, ma arriva sul banco il martedì sera, e quindi non si può usare per
rifare il pranzo del martedì.

Infine, come il soffritto della dispensa serve a tutti i cuochi, una feature
preparata bene viene riusata da dieci modelli diversi, e si prepara una volta
sola.

`````

`````{tab} Superiore

Un feature store ha tipicamente due componenti. L’**offline store** conserva lo
storico completo delle feature ed è ottimizzato per letture di grandi volumi: è
la sorgente da cui si costruiscono i dataset di addestramento. L’**online
store** conserva invece l'ultimo valore di ogni feature ed è ottimizzato per
letture a bassissima latenza: è il componente che il servizio interroga quando
deve rispondere in millisecondi. Entrambi sono alimentati dalla stessa
*definizione*, e questa condivisione elimina alla radice le incoerenze nel
calcolo delle feature tra addestramento e produzione. Le statistiche con cui il
modello le normalizza, invece, vanno conservate insieme al modello.

Il requisito tecnico più insidioso che un feature store deve soddisfare è la
**point-in-time correctness**. Quando si costruisce un esempio di addestramento
etichettato al tempo $t$, le sue feature vanno calcolate usando soltanto i dati
già disponibili al tempo $t$. Un valore aggregato che include informazione
successiva a $t$ dà al modello una conoscenza del futuro che in produzione non
avrà mai: è una forma di *data leakage* temporale, che gonfia le metriche in
laboratorio e le fa crollare sul campo.

Formalmente si tratta di un *as-of join*. Per un esempio dell'entità $e$
etichettato all'istante $t$, il valore di ogni feature $f$ è l'ultimo
registrato non oltre l'istante $t - \delta_f$,

$$
x_f(e, t) = v_f(e, s^\ast), \qquad
s^\ast = \max\{\, s \le t - \delta_f : \text{esiste } v_f(e, s) \,\},
$$

dove $v_f(e, s)$ è il valore riferito all'evento accaduto all'istante $s$, e
$\delta_f$ è il ritardo con cui quel valore diventa disponibile al servizio.
In Pandas questa operazione si esegue con `pd.merge_asof`. Il ritardo si
dimentica facilmente, ma gli istanti che contano sono quelli in cui il dato è
*arrivato* al sistema, non quelli in cui l'evento è *accaduto*. Un join basato
soltanto sul tempo dell'evento rispetta $s \le t$ e lascia comunque trapelare
il futuro, perché il valore era già presente nell'archivio storico ma non
ancora nel servizio. Implementare a mano un *point-in-time join* corretto è
laborioso, ed è una delle ragioni per cui il feature store esiste come
componente dedicato.

`````

## Training–serving skew

Il guasto che il feature store serve a prevenire è ben noto, ed è fra i
più insidiosi perché è silenzioso. Si verifica quando una feature viene
calcolata in un modo mentre il modello impara e in un modo *anche solo
leggermente diverso* mentre risponde. Il modello, tarato sui numeri prodotti
dal primo calcolo, si trova davanti numeri che hanno un altro significato, e
sbaglia senza che niente lo segnali: non compare nessun messaggio d'errore, e
nessun programma si ferma.

Il nome inglese del guasto è **training–serving skew**: *skew* indica uno
scostamento fra due cose che dovrebbero coincidere, in questo caso il calcolo
fatto durante l'addestramento e quello fatto durante il servizio.

`````{tab} Elementare

È come tarare una bilancia in grammi e poi, senza dirlo a nessuno, usarla per
pesare in once. Sullo schermo non lampeggia nessun errore: i numeri arrivano,
sembrano plausibili, e il risultato è semplicemente sbagliato.

L'esempio classico è la normalizzazione, l'operazione con cui si porta ogni
variabile su una scala confrontabile prima di darla al modello. Invece del
valore grezzo, il modello riceve un numero che dice di quanto quel valore sta
sopra o sotto la media degli altri valori, e quel «di quanto» si misura in
scarti tipici, cioè in quanto i valori si allontanano di solito dalla media. In
questo modo un importo in euro e un'età in anni diventano paragonabili. La
media e lo scarto tipico si calcolano una volta sola, sui dati di
addestramento, e poi si congelano: fanno parte del modello quanto i pesi.

In produzione, per una svista, qualcuno ricalcola media e scarto tipico sul
*singolo lotto* appena arrivato, e da quel momento la bilancia mente. In
addestramento «alto» voleva dire «più alto della media di tutti». Se però la
media si ricalcola sul piccolo gruppo appena arrivato, e quel gruppo contiene
soltanto importi alti, gli importi, nel loro insieme, non sembrano più fuori
dal comune rispetto a quella media: il gruppo appare normale. Così il modello
smette di sospettare di buona parte del lotto più sospetto che abbia mai
ricevuto. Fra il programma corretto e quello bacato la differenza è una riga
sola.

`````

`````{tab} Superiore

Sia $x$ una feature e $z = (x - \mu)/\sigma$ la sua versione standardizzata,
dove $\mu$ e $\sigma$ sono la media e la deviazione standard. La regola
vincolante è che $\mu$ e $\sigma$ siano statistiche dell'insieme di
addestramento, stimate una volta e poi *congelate*: fanno parte del modello
tanto quanto i pesi. Usarle in addestramento e ricalcolarle in produzione su un
altro campione viola l'ipotesi sotto cui il modello è stato ottimizzato. La
versione corretta applica le $\mu,\sigma$ dell'addestramento; quella errata
ricalcola $\mu_{\text{batch}},\sigma_{\text{batch}}$ sul lotto corrente, e ne
azzera di fatto la media. Un lotto anomalo, composto tutto di importi alti,
viene così ricondotto a zero, e il modello non riesce più a riconoscerlo come
anomalo nel suo insieme.

`````

```python
import numpy as np

rng = np.random.default_rng(0)

# --- addestramento ---
# una sola feature: l'importo di una transazione, in euro
X_train = rng.normal(loc=100.0, scale=20.0, size=10_000)

# statistiche "congelate" al momento dell'addestramento
mu, sigma = X_train.mean(), X_train.std()

# modellino lineare gia' addestrato sulla feature normalizzata z = (x - mu)/sigma
# lo score passa in una sigmoide -> probabilita' che la transazione sia una frode
w, b = 1.5, -0.2


def sigmoide(t):
    return 1.0 / (1.0 + np.exp(-t))


def predici_corretto(x):
    z = (x - mu) / sigma          # normalizza con le statistiche DEL TRAINING
    return sigmoide(w * z + b)


def predici_bacato(x_batch):
    # BUG: normalizza con media/std DEL BATCH corrente, non del training
    z = (x_batch - x_batch.mean()) / x_batch.std()
    return sigmoide(w * z + b)


# in produzione arriva un batch anomalo: importi molto piu' alti del solito
X_prod = rng.normal(loc=160.0, scale=20.0, size=32)

p_ok = predici_corretto(X_prod)
p_bug = predici_bacato(X_prod)

print("prob. media di frode (corretta):", round(float(p_ok.mean()), 3))
print("prob. media di frode (bacata):  ", round(float(p_bug.mean()), 3))
print("scarto massimo sulle predizioni:", round(float(np.abs(p_ok - p_bug).max()), 3))
allarmi_ok, allarmi_bug = int((p_ok > 0.5).sum()), int((p_bug > 0.5).sum())
print("allarmi oltre 0.5 (corretta):   ", allarmi_ok, "su", len(X_prod))
print("allarmi oltre 0.5 (bacata):     ", allarmi_bug, "su", len(X_prod))
```

```text
prob. media di frode (corretta): 0.967
prob. media di frode (bacata):   0.454
scarto massimo sulle predizioni: 0.793
allarmi oltre 0.5 (corretta):    32 su 32
allarmi oltre 0.5 (bacata):      13 su 32
```

[Lo stesso identico modello, sugli stessi identici dati, dà due risposte molto
diverse]{.pt-matita}. La pipeline corretta riconosce il lotto come sospetto: la
probabilità media di frode è $0{,}97$, e tutte e 32 le transazioni superano una
soglia d'intervento di $0{,}5$. Quella bacata, che ricentra ogni lotto su sé
stesso, cancella l'anomalia e scende a $0{,}45$. Il lotto, per questa pipeline,
non diventa innocuo ma un caso da testa o croce: con la stessa soglia il
sistema antifrode ferma 13 transazioni su 32 e lascia passare le altre
diciannove. Sulle singole transazioni la differenza fra le due risposte arriva
a $0{,}79$, e nessun errore o avviso segnala che le predizioni sono sbagliate.
Per questo la definizione di una feature deve stare in *un posto solo*,
condiviso fra addestramento e servizio, e questo è il compito del feature
store; la media e la deviazione standard dell'addestramento, da parte loro, si
congelano e viaggiano con il modello.

## Validare i dati in ingresso

Il *training–serving skew* è un bug nel *calcolo* delle feature. Un'intera
famiglia di problemi nasce invece prima, nel dato grezzo stesso: un campo che
cambia unità di misura, una colonna che all'improvviso si riempie di valori
nulli, un codice prodotto mai comparso prima. Nel software tradizionale un
ingresso malformato fa fallire il programma, e l'errore si nota subito. Un
modello, invece, restituisce quasi sempre un numero: anche se riceve dati privi
di senso, purché della forma giusta, produce comunque una predizione dall'aria
rispettabile. Per questo i dati in ingresso vanno validati esplicitamente,
prima che arrivino al modello.

`````{tab} Elementare

Al ricevimento merci di un supermercato qualcuno controlla ogni bancale: è il
prodotto giusto? La quantità è quella dell'ordine? Ci sono confezioni rotte o
scadute? Il bancale che non supera il controllo non entra. La validazione dei
dati fa lo stesso, e verifica quattro cose. La prima è lo schema: ci sono tutte
le colonne attese, e ciascuna è del tipo giusto (un'età è un numero, non la
parola «trenta»)? La seconda è l'intervallo: i valori sono plausibili (un'età
tra 0 e 120, un importo non negativo)? La terza sono i valori mancanti: quali
caselle sono vuote, e quali possono esserlo? La quarta sono le distribuzioni: i
numeri di oggi somigliano a quelli di ieri, nel valore tipico e nel modo in cui
si spargono intorno a esso, e le categorie arrivano nelle stesse proporzioni?

Schema, intervallo e caselle vuote si controllano su ogni singola scheda (in
gergo un *record*), e costano pochissimo. Le distribuzioni, invece,
si controllano solo guardando molte schede insieme, perché una scheda da sola
non ha una media.

`````

`````{tab} Superiore

La validazione dei dati rientra in una delle quattro aree del ML Test Score
{cite}`breck2017ml`, la griglia di valutazione che misura la maturità di un
sistema di ML: è l'area su feature e dati, che comprende test sullo schema
delle feature, sui loro intervalli e sul fatto che ogni feature apporti valore.
I controlli si collocano su due livelli. Quelli puntuali (tipo, obbligatorietà,
intervallo, assenza di `NaN`) si applicano a ogni record isolato, sono
economici e sono quelli che il codice mette in pratica. I controlli
distribuzionali (la media di una feature si è spostata? la proporzione di una
categoria è raddoppiata?) richiedono invece di confrontare un lotto con una
*baseline* di riferimento, e a quel punto la validazione statica sfuma nel
monitoraggio del *dataset shift* {cite}`quinonero2009dataset`. Del dataset
shift abbiamo dato l'inquadramento statistico in {doc}`Quando i dati cambiano
</MachineLearning/dati-che-cambiano>`; il suo lato operativo, cioè sorvegliare
le distribuzioni nel tempo e decidere quando riaddestrare, si trova in
{doc}`Sorvegliare un modello vivo </MLOps/monitoring-e-drift>`. Il codice resta
al primo livello: fermare all'ingresso il record palesemente malformato.

`````

```python
from math import isnan

# schema: per ogni campo, il tipo atteso, l'intervallo ammesso e se e' obbligatorio
SCHEMA = {
    "eta":     {"tipo": int,   "min": 0,   "max": 120,   "obbligatorio": True},
    "importo": {"tipo": float, "min": 0.0, "max": 1e6,   "obbligatorio": True},
    "citta":   {"tipo": str,                             "obbligatorio": True},
}


def valida(record, schema):
    """Controlla un record (dict) contro lo schema; ritorna la lista degli errori."""
    errori = []
    for campo, regole in schema.items():
        # 1) valore assente o nullo
        if campo not in record or record[campo] is None:
            if regole.get("obbligatorio"):
                errori.append(f"{campo}: valore mancante")
            continue
        valore = record[campo]
        # 2) NaN, il "buco" numerico di NumPy/Pandas
        if isinstance(valore, float) and isnan(valore):
            errori.append(f"{campo}: NaN")
            continue
        # 3) tipo sbagliato
        if not isinstance(valore, regole["tipo"]):
            atteso = regole["tipo"].__name__
            errori.append(f"{campo}: tipo {type(valore).__name__}, atteso {atteso}")
            continue
        # 4) fuori dall'intervallo ammesso
        if "min" in regole and valore < regole["min"]:
            errori.append(f"{campo}: {valore} sotto il minimo {regole['min']}")
        if "max" in regole and valore > regole["max"]:
            errori.append(f"{campo}: {valore} oltre il massimo {regole['max']}")
    return errori


records = [
    {"eta": 34, "importo": 250.0, "citta": "Milano"},          # valido
    {"eta": 200, "importo": 90.0, "citta": "Roma"},            # eta fuori range
    {"eta": 41, "importo": float("nan"), "citta": "Napoli"},   # importo NaN
    {"eta": 29, "importo": 60.0},                              # citta mancante
    {"eta": "trenta", "importo": 15.0, "citta": "Torino"},     # eta di tipo sbagliato
    {"eta": True, "importo": 10.0, "citta": "Bari"},           # eta booleana
    {"eta": 52, "importo": 250, "citta": "Genova"},            # importo intero
]

for i, r in enumerate(records):
    errori = valida(r, SCHEMA)
    print(f"record {i}:", "OK" if not errori else " | ".join(errori))
```

```text
record 0: OK
record 1: eta: 200 oltre il massimo 120
record 2: importo: NaN
record 3: citta: valore mancante
record 4: eta: tipo str, atteso int
record 5: OK
record 6: importo: tipo int, atteso float
```

Il validatore è breve, ma è il controllo d'ingresso del sistema: ogni record
che arriva viene accettato o respinto secondo regole esplicite, e i record
respinti vengono segnalati, con il motivo, invece di entrare nel modello senza
che nessuno se ne accorga.

Questo controllo, però, ha due falle, e le mostrano i record 5 e 6 dell'uscita.
La prima riguarda il record 5. In Python i valori vero e falso sono in realtà
dei numeri: vero vale uno e falso vale zero. Ne segue che un'età scritta come
«vero» supera entrambi i controlli sull'età: quello sul tipo, perché vero *è*
un numero intero, e quello sull'intervallo, perché uno sta fra zero e
centoventi. Il validatore dichiara corretto il record, che invece non lo è
affatto. Il caso si presenta, ad esempio, quando due colonne vengono scambiate,
e una colonna di sì e no, letta come vero e falso, finisce al posto dell'età: è
il genere di guasto silenzioso che un CSV, senza tipi dichiarati, lascia
passare.

La seconda falla, nel record 6, è il rovescio della prima: un importo di 250
euro scritto senza decimali è un dato valido, ma il validatore lo respinge,
perché `250` è un intero e lo schema richiede un numero con la virgola. Le due
correzioni vanno quindi in direzioni opposte. Per l'età serve il tipo *esatto*
(`type(valore) is int`), che esclude il booleano (gli interi di NumPy, che già
`isinstance` respinge, vanno prima convertiti); per l'importo serve un tipo più
ampio, che accetti interi e decimali ed escluda soltanto i booleani.

In un sistema reale questo schema si arricchisce: soglie sul numero di valori
mancanti tollerati, controlli di coerenza fra un campo e l'altro, il
collegamento con i controlli sulle distribuzioni. La struttura di fondo, però,
resta la stessa: dichiarare che cosa ci si aspetta dai dati e verificarlo prima
di fidarsene. Trattare i dati come il codice significa questo: [dare loro un
contratto, e farlo rispettare]{.pt-matita}.

## Collaudare il modello, non solo i dati

La validazione ferma all'ingresso i dati malformati. Resta da collaudare il
modello, e per questo l'accuratezza su un insieme di prova tenuto da parte non
basta: misura quanto spesso il modello indovina su esempi simili a quelli
dell'addestramento, ma non dice niente di che cosa fa davanti a casi che
l'addestramento non conteneva. Il **collaudo comportamentale** (*behavioral
testing*) osserva il modello dall'esterno: gli si forniscono ingressi scelti
apposta e si controlla che cosa produce, senza guardare come è fatto
all'interno, alla maniera del *black-box testing* dei programmi. Il metodo più
noto è CheckList, di Ribeiro, Wu, Guestrin e Singh {cite}`ribeiro2020beyond`.

`````{tab} Elementare

Un'officina che collauda un'auto non si limita a contare i chilometri
percorsi senza problemi: prova i freni sul bagnato, la tenuta in curva,
l'accensione a freddo. Ogni prova è pensata apposta per verificare una sola
capacità.

Con un modello che legge le recensioni di un ristorante si fa lo stesso, con
tre tipi di prova. Il primo controlla il minimo indispensabile: frasi
semplicissime di cui si conosce la risposta, come «il servizio non era buono»,
che deve essere giudicata negativa. Con il secondo si verifica l'indifferenza:
si modifica un dettaglio che non deve contare, come la città, e la risposta
deve restare la stessa. Il terzo riguarda la direzione in cui si sposta il
giudizio: si aggiunge una lamentela a una lode, e il giudizio non deve salire.

Le frasi non si scrivono a mano una per una. Si prepara un modulo con degli
spazi vuoti («il ___ non era ___») e lo si riempie con elenchi di parole, così
che una sola prova diventi centinaia di frasi. Le prove dell'indifferenza e
della direzione, inoltre, non richiedono di conoscere la risposta giusta,
perché basta confrontare la risposta prima e dopo la modifica: per questo si
possono fare anche su recensioni vere che nessuno ha mai etichettato.

Il collaudo trova i difetti che nasconde il voto medio, cioè la percentuale di
risposte giuste sulle recensioni dell'archivio. Un modello può giudicare
correttamente tutte le recensioni del suo archivio e sbagliare ogni negazione,
se nell'archivio le negazioni non c'erano: il voto medio misura il modello
sugli esempi che somigliano a quelli già visti, mentre le prove lo misurano
sulle capacità che si decide di verificare. Chi collauda in questo modo trova
di più: in un esperimento con persone pratiche del campo, chi disponeva
dell'elenco delle capacità da verificare e dei moduli ha scritto più del doppio
dei test, e trovato quasi il triplo dei difetti, rispetto a chi lavorava senza.

I limiti sono gli stessi dell'officina. Le prove trovano soltanto i difetti
che qualcuno ha pensato di cercare. Il numero di prove fallite non dice quante
volte il modello sbaglierà in servizio, perché le frasi sono scelte apposta e
non estratte da quelle che arrivano davvero. E una prova superata dice che
quei casi passano, non che il modello possieda la capacità.

`````

`````{tab} Superiore

CheckList organizza il collaudo in una matrice. Sulle righe stanno le
*capacità* (vocabolario, tassonomia, robustezza, entità nominate, equità,
tempo, negazione, coreferenza, ruoli semantici, logica: un elenco che gli
autori dichiarano non esaustivo), sulle colonne tre tipi di test. Il *Minimum
Functionality Test* (MFT) è un insieme di esempi semplici con l'etichetta
attesa, analogo al test di unità, e serve a scoprire quando il modello aggira
una capacità con una scorciatoia. L’*Invariance test* (INV) applica una
perturbazione che conserva l'etichetta (un nome di luogo, un refuso) e
richiede che la predizione non cambi. Il *Directional Expectation test* (DIR)
applica una perturbazione con un effetto atteso e richiede che la predizione
si muova soltanto in quel verso.

Gli esempi si generano da template: gli spazi di ciascun template si
riempiono con dei lessici, prendendo il prodotto cartesiano delle scelte. I
riempimenti possono essere suggeriti da un modello di linguaggio mascherato
(nel lavoro originale RoBERTa, una versione di BERT addestrata più a lungo e
su più dati). INV e DIR non richiedono un'etichetta di partenza, perché
confrontano due predizioni fra loro: si possono generare anche perturbando dati
reali non annotati, in quantità che gli MFT non consentono.

La premessa del metodo è che l'accuratezza misurata su dati tenuti da parte
sovrastima spesso le prestazioni, perché quei dati non coprono tutti i casi e
condividono i bias dell'insieme di addestramento. Nell'analisi del sentiment
il metodo ha trovato fallimenti frequenti su capacità elementari, come la
negazione, sia in servizi commerciali sia in modelli di ricerca affinati con
accuratezze oltre il 90% sul loro insieme di prova.

In uno studio con diciotto partecipanti (otto dall'industria, dieci
dall'università), ciascuno aveva due ore per collaudare un modello affinato a
riconoscere le domande duplicate (il compito QQP). Chi disponeva dell'elenco
delle capacità e dei template ha scritto più del doppio dei test di chi
lavorava senza (13,5 contro 5,8 in media) e ha trovato quasi il triplo dei
difetti da correggere (6,2 contro 2,2). Il conteggio considera soltanto i
difetti a cui i partecipanti stessi attribuivano una gravità di almeno 3 su 5.

I limiti dipendono da come il metodo è costruito. I test coprono soltanto le
capacità a cui qualcuno ha pensato; un tasso di fallimento su casi costruiti
non stima la frequenza dell'errore in produzione, perché i casi non sono
campionati dal traffico; e superare un template non garantisce la capacità al
di fuori di quel template. Nella griglia di Breck e colleghi
{cite}`breck2017ml` i test del modello sono un'area a sé, che comprende fra
l'altro la qualità su tutti i sottoinsiemi importanti dei dati. Il collaudo
comportamentale, venuto dopo e in modo indipendente, risponde con uno
strumento più specifico a un'esigenza che quell'area aveva già individuato.

`````

Il codice addestra un piccolo classificatore di recensioni su frasi costruite
senza negazioni, ne misura l'accuratezza sul suo insieme di prova e poi lo
collauda con i tre tipi di test.

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
positivi = ["ottimo", "buono", "delizioso", "gentile", "pulito", "rapido"]
negativi = ["pessimo", "cattivo", "freddo", "scortese", "sporco", "lento"]
cose = ["il servizio", "il piatto", "il cameriere", "il locale", "il conto", "il vino"]
citta = ["Milano", "Roma", "Napoli", "Torino", "Bari", "Genova"]

def frase(cosa, aggettivo, luogo):
    return f"a {luogo} {cosa} era {aggettivo}"

def campione(k):
    """Recensioni costruite a tavolino: nessuna con una negazione."""
    testi, etichette = [], []
    for _ in range(k):
        buona = rng.random() < 0.5
        agg = rng.choice(positivi if buona else negativi)
        testi.append(frase(rng.choice(cose), agg, rng.choice(citta)))
        etichette.append(int(buona))
    return testi, np.array(etichette)

X_tr, y_tr = campione(400)
X_te, y_te = campione(200)
vett = CountVectorizer().fit(X_tr)
modello = LogisticRegression().fit(vett.transform(X_tr), y_tr)
prevedi = lambda testi: modello.predict(vett.transform(testi))
print(f"accuratezza sul test: {(prevedi(X_te) == y_te).mean():.2f}")

# 1) funzionalità minima: la negazione rovescia il giudizio
negate = [frase(c, "non " + a, "Roma") for c in cose for a in positivi]
print(f"negazioni classificate negative: {(prevedi(negate) == 0).mean():.2f}")
# 2) invarianza: cambiare città non deve cambiare niente
base = [frase(c, a, "Milano") for c in cose for a in positivi + negativi]
altre = [frase(c, a, "Bari") for c in cose for a in positivi + negativi]
print(f"stessa risposta cambiando città: {(prevedi(base) == prevedi(altre)).mean():.2f}")
# 3) aspettativa direzionale: una lamentela in più non deve alzare il giudizio
p = lambda testi: modello.predict_proba(vett.transform(testi))[:, 1]
lodi = [frase(c, a, "Torino") for c in cose for a in positivi]
con_lamentela = [t + ", ma il conto era " + n for t, n in zip(lodi, negativi * 6)]
print(f"lodi che con una lamentela calano: {(p(con_lamentela) < p(lodi)).mean():.2f}")
```

```text
accuratezza sul test: 1.00
negazioni classificate negative: 0.00
stessa risposta cambiando città: 1.00
lodi che con una lamentela calano: 1.00
```

Sul suo insieme di prova il modello non sbaglia niente, eppure il collaudo
trova un difetto che quell'accuratezza non poteva rivelare. Nessuna negazione
viene classificata negativa: nell'addestramento la parola «non» non compariva,
e il modello scarta le parole che non ha mai visto. Anche se l'avesse vista,
un modello che somma un peso per ogni parola darebbe a «non» un unico
contributo, uguale davanti a «buono» e davanti a «pessimo»: potrebbe abbassare
il giudizio su «non buono» soltanto abbassando insieme quello su «non
pessimo». Le altre due prove sono invece superate: cambiare città non modifica
nessuna risposta, e una lamentela fatta di parole note abbassa il giudizio su
ogni lode. [L'accuratezza piena e il collaudo misurano due cose diverse, e solo
il secondo dice dove il modello si rompe]{.pt-matita}.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Nel machine learning il codice cambia poco, mentre i dati cambiano di
  continuo: per questo i dati si conservano, si controllano e si sorvegliano
  con la stessa cura che di solito si riserva al programma.
- Versionare i dati vuol dire tenere la cronologia di una tabella come quella
  di un documento condiviso, senza duplicare enormi quantità di file: si passa
  il dataset in un tritatutto che ne ricava un codice corto, e si conserva quel
  codice. Se cambia anche un solo pixel, il codice cambia del tutto.
- Una pipeline è una filiera per i dati: passaggi collegati, ognuno con il suo
  compito e il suo controllo, eseguiti sempre nello stesso ordine e senza
  ritocchi a mano che non lascino traccia. Senza questa disciplina diventa una
  giungla di tubature, in cui nessuno sa più dove porti ciascun tubo.
- Conta anche il formato in cui i dati restano fra una stazione e l'altra.
  L'archivio per colonna (Parquet) legge solo le poche voci che servono,
  invece di attraversare tutte le schede, e si comprime meglio, perché un
  valore che si ripete si scrive una volta sola. Dove non c'è niente che si
  ripeta, come in una colonna di orari sempre diversi, serve un altro
  accorgimento (scrivere soltanto i salti fra un orario e il successivo), che
  va chiesto apposta. Il CSV va bene per passare una tabella a una persona,
  non per il resto.
- Un bug classico, e silenzioso, è calcolare una stessa informazione in un
  modo mentre il modello impara e in un modo appena diverso mentre risponde:
  sullo schermo non compare nessun errore, ma le predizioni sono sbagliate. Il
  rimedio è definire l'informazione in un posto solo (la dispensa comune, il
  *feature store*) e prenderla da lì in tutti e due i momenti.
- I dati che arrivano si controllano alla porta, come la merce al ricevimento
  di un supermercato: ci sono tutte le colonne? i valori sono plausibili? quali
  caselle sono vuote? I dati che non superano il controllo vengono segnalati,
  con il motivo, invece di finire dentro il modello. Il controllo va scritto
  con cura: chiedere «è un numero?» lascia passare anche un «vero», che in
  Python è a tutti gli effetti un numero, e chiedere «è un numero con la
  virgola?» respinge un importo tondo perfettamente valido.
- Anche il modello va collaudato, e il voto medio sugli esempi messi da parte
  non basta. Si preparano prove che verificano ciascuna una sola capacità (una
  lode negata deve essere giudicata negativa, cambiare città non deve contare,
  una lamentela non deve far salire il giudizio), e così si trovano i difetti
  che il voto medio nasconde. Si trovano però soltanto quelli che qualcuno ha
  pensato di cercare, e una prova superata non dimostra che il modello abbia la
  capacità.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Nel ML il codice è spesso la parte stabile e i dati la parte che cambia:
  l'approccio data-centric sposta l'attenzione dal perfezionare il modello al
  migliorare i dati, e tratta i dati come artefatti a pieno titolo
  (versionati, testati, sorvegliati {cite}`huyen2022designing`).
- Per versionare i dati `git` non basta, perché i file sono grandi e binari:
  si usa come indirizzo l’hash del contenuto (*content-addressable storage*),
  da cui discendono l'immutabilità, la deduplicazione e l'integrità; sopra
  questi indirizzi si costruisce il lineage, che lega ogni modello ai dati
  esatti che l'hanno prodotto. Gli strumenti che implementano questo schema
  cambiano, ma il meccanismo è quello con cui `git` indirizza i propri
  oggetti.
- Una pipeline di dati (estrazione → pulizia → feature → training) va resa
  riproducibile e orchestrata, come un DAG di stadi idempotenti, perché non
  degeneri nella *pipeline jungle*; automatizzarla per intero è il cuore della
  CD4ML {cite}`sato2019continuous`.
- Conta anche il formato in cui i dati restano fra uno stadio e l'altro. Un
  formato colonnare (Parquet) legge solo le colonne che servono e salta interi
  blocchi grazie alle statistiche; comprime meglio, perché i valori simili sono
  vicini (rispetto al CSV, su duecentomila righe, 16,6 volte su colonne
  categoriche, 2,1 su numeri casuali, fra 2,4 e 3,2 su una tabella mista, e
  sotto il tre su istanti ordinati finché non si chiede la *delta encoding*,
  che porta il rapporto fra 8,1 e 22,8); e ha uno schema con i tipi, che al CSV
  manca. Arrow è colonnare anch'esso, ma in memoria, e serve a passare una
  tabella fra processi o linguaggi senza convertirla. CSV per una persona,
  Parquet per tutto il resto.
- Il feature store centralizza la definizione delle feature: un'unica
  definizione in addestramento (*offline*) e in produzione (*online*), il riuso
  tra modelli, la freschezza dei valori e la point-in-time correctness contro
  il *leakage* temporale (un *as-of join* che tiene conto anche del ritardo con
  cui ogni valore arriva al servizio).
- Il training–serving skew è un bug silenzioso tipico: una feature calcolata in
  modo diverso in addestramento e in produzione (ad esempio normalizzata con le
  statistiche del batch invece che con quelle congelate dell'addestramento)
  falsa le predizioni senza sollevare alcun errore.
- La validazione dei dati in ingresso (schema, tipi, intervalli, valori
  mancanti, distribuzioni) rientra nell'area «feature e dati» del ML Test Score
  {cite}`breck2017ml`. I controlli puntuali fermano il record malformato,
  mentre quelli distribuzionali sfumano nel monitoraggio del *dataset shift*
  {cite}`quinonero2009dataset`. Il controllo di tipo richiede attenzione:
  `isinstance` accetta i sottotipi, e in Python `bool` è un `int`; d'altra
  parte un tipo troppo stretto (`float`) respinge un `int` valido.
- Il collaudo comportamentale (CheckList {cite}`ribeiro2020beyond`) incrocia le
  capacità con tre tipi di test (MFT, INV, DIR), generati da template o, per
  gli ultimi due, perturbando dati reali: trova i difetti che l'accuratezza su
  dati tenuti da parte non rivela, ma soltanto sulle capacità che qualcuno ha
  pensato di verificare.
```
`````
