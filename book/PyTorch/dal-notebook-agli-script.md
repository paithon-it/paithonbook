---
titolo_ricerca: "Dal notebook agli script: organizzare il codice"
descrizione: "Come passare dal notebook a un progetto in script: cinque file,
  una responsabilità ciascuno, punto d'ingresso, riproducibilità e quando non
  modularizzare."
---
# Dal notebook agli script

Quando si sperimenta si lavora quasi sempre in un notebook, un quaderno
interattivo: una pagina divisa in celle, ciascuna con un frammento di codice.
Le celle si eseguono una alla volta premendo un tasto, e il risultato compare
subito sotto. È uno strumento molto comodo, perché lascia liberi di provare una
riga, guardare il numero che produce e cambiarla. Dalla stessa libertà nasce
però il suo difetto: le celle si possono eseguire in qualunque ordine, anche
diverso da quello in cui compaiono nella pagina.

Il difetto si vede con una prova sul notebook che usi più spesso: premi
*Restart & Run All*, cioè «ricomincia da zero ed esegui tutto in ordine», e
osserva che cosa succede. Molto spesso qualcosa non torna. La cella 43, ad
esempio, usa una variabile definita nella cella 12, che nel frattempo è stata
cancellata. Una funzione è stata scritta più volte: la versione giusta è la
terza, ma le prime due sono ancora nella pagina. E il modello che ha dato il
risultato migliore è stato addestrato con un learning rate che nessuno ha
annotato, e che ora non compare più nel codice.

La {numref}`fig-notebook-fuori-ordine` mette a confronto i due ordini: quello in
cui le celle sono state eseguite, un clic dopo l'altro, e quello in cui sono
scritte nella pagina. Finché si sperimenta, il notebook fa da laboratorio; a un
certo punto, però, il laboratorio va trasformato in un prodotto.

```{figure} ../figures/notebook-fuori-ordine.svg
:name: fig-notebook-fuori-ordine
:alt: "A sinistra un notebook: cinque celle in colonna, ciascuna con fra parentesi quadre il numero della sua ultima esecuzione. Dall'alto in basso i numeri sono 3, poi una cella cancellata che portava x uguale a 3, poi 7, poi 43 che assegna y, poi una cella mai eseguita con le parentesi vuote. Tre frecce ricurve a lato collegano le celle nell'ordine in cui sono state davvero eseguite, 3, 7, 12, 43, e quell'ordine sale e scende invece di seguire la pagina. La cella 43 usa x, e una linea sottile la collega alla cella cancellata, dove x nasceva e dove adesso non c'è più niente. A destra lo stesso programma come script: le cinque righe in fila, x uguale a 3 al suo posto, e una sola freccia dritta che le percorre dall'alto in basso una volta sola."
:width: 96%

Il numero fra parentesi quadre dice in quale ordine la cella è stata eseguita
l'ultima volta, e le frecce seguono quell'ordine: salgono e scendono lungo la
pagina, che invece si legge dall'alto in basso. La cella `[43]` funziona perché
una cella poi cancellata, la `[12]`, aveva lasciato la sua variabile in
memoria; chi rilegge la pagina, però, non trova più dove quella variabile
nasca. Nello script la riga che la definisce c'è, al secondo posto.
```

Per rendere ripetibile un esperimento bastano cinque normali file di Python e
un comando lanciato dal terminale, senza uscire da PyTorch e senza aggiungere
altri strumenti. Il terminale è la finestra in cui i comandi non si danno con
un clic ma si scrivono, e il computer risponde. Questi file e il comando sono
il primo passo verso la «messa in produzione» di un modello, cioè verso un
modello che lavora anche per chi non
l'ha scritto. Il percorso prosegue nella {doc}`sezione dal notebook alla
produzione </MLOps/dal-notebook-alla-produzione>`, nel capitolo sull'MLOps.

## Il laboratorio e il prodotto

`````{tab} Elementare
Un notebook somiglia a una cucina in cui si fanno prove: assaggi, aggiungi un
ingrediente, butti via ciò che non va, tieni tre pentole sul fuoco insieme. È
il posto giusto per capire se un'idea funziona, perché non ti obbliga a essere
ordinato.

Quando salvi la pagina, però, non tutto resta. Conservi i piatti riusciti e i
numerini che dicono in che ordine hai acceso i fornelli l'ultima volta; non
conservi che cosa bolliva nelle pentole, e
nemmeno le prove che nel frattempo hai buttato via. [Uno script, invece, è la
ricetta scritta: chiunque la segua ottiene lo stesso piatto, con i passi nello
stesso ordine, senza doverti chiedere niente]{.pt-matita}.

Il momento di passare dalla cucina di prova alla ricetta si riconosce sempre
allo stesso modo: cominci a rilanciare la stessa cosa cambiando soltanto un
numero. Se provi cinque learning rate diversi modificando a mano una cella,
ottieni cinque esecuzioni, e domani non ricorderai in che cosa differivano. Se
invece lanci le stesse cinque prove dal terminale, con `--lr 0.01`,
`--lr 0.001` e così via, i comandi restano scritti nella cronologia del
terminale, e le cinque prove diventano un esperimento che si può rileggere,
non un ricordo.

Con una ricetta scritta si possono fare anche cose che una cucina non
permette. Se metti accanto la ricetta di ieri e quella di oggi, una sola riga
ti dice che cosa è cambiato: il sale, passato da cinque grammi a otto. Due
fotografie della cucina a fine serata non te lo direbbero mai, e il file del
notebook, che contiene anche tutti i piatti usciti dal forno, somiglia più alle
fotografie che alla ricetta.

La ricetta, poi, si può consegnare a qualcuno che la esegue ogni mattina alle
sei, senza che tu sia presente. Se ne può anche provare un solo passaggio, ad
esempio la salsa, senza cucinare tutta la cena, perché quel passaggio è scritto
a parte.
`````

`````{tab} Superiore
La differenza fra i due strumenti è quella fra **stato implicito** e **stato
esplicito**. Nel notebook lo stato si trova nel kernel, e il documento salvato
registra per ogni cella il numero della sua ultima esecuzione: non la
storia delle esecuzioni, né le celle cancellate nel frattempo. Ne segue che il
documento, da solo, non basta a stabilire come si riottengono i suoi output.
[Un notebook è riproducibile solo se lo si riesegue da kernel pulito,
dall'alto in basso]{.pt-matita}, e nulla nel file garantisce che sia andata
così.

Uno script, invece, ha un unico **punto d'ingresso** e un ordine totale delle
istruzioni, e tutto ciò che varia da un'esecuzione all'altra gli arriva dagli
argomenti della riga di comando. In altri termini, input, output e parametri
sono dichiarati.

Ne discendono tre vantaggi immediati. Lo script si può mettere sotto controllo
di versione in forma leggibile, mentre il `.ipynb` è un JSON che contiene anche
gli output, e il suo `diff` è illeggibile. Si può inserire in una pipeline di CI
o affidare a uno scheduler. Infine si può testare, perché ogni funzione si
importa da un test senza eseguire il resto del programma.
`````

## Cinque file, cinque responsabilità

La divisione in cinque file viene dal capitolo *PyTorch Going Modular* del
corso di Daniel Bourke, *Learn PyTorch for Deep Learning*: i nomi dei file sono
quelli del corso, mentre i nomi delle funzioni sono adattati. Il numero cinque
non ha niente di speciale: corrisponde alla struttura di quel capitolo,
tradotta in file.

```text
progetto/
├── data_setup.py     # dai file ai DataLoader
├── model_builder.py  # la definizione del modello
├── engine.py         # un'epoca di addestramento, un'epoca di valutazione
├── utils.py          # salvataggio, semi, funzioni di servizio
└── train.py          # il punto d'ingresso: mette insieme gli altri quattro
```

Il file centrale è `engine.py`, che contiene il training loop della sezione
[sull'addestramento](addestramento.md) suddiviso in due funzioni. Le due
funzioni non contengono nulla di specifico dei dati o del modello, e per questo
si possono riusare in qualunque progetto di classificazione: l'unica parte
legata al compito è il conteggio delle risposte corrette.

```python
# engine.py
import torch

def passo_addestramento(modello, loader, criterio, ottimizzatore, device):
    """Un'epoca di addestramento. Restituisce (perdita media, accuratezza)."""
    modello.train()
    perdita_tot, corretti, totale = 0.0, 0, 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logit = modello(X)
        perdita = criterio(logit, y)

        ottimizzatore.zero_grad()
        perdita.backward()
        ottimizzatore.step()

        perdita_tot += perdita.item() * X.size(0)   # .item(): niente grafo trattenuto
        corretti += (logit.argmax(dim=1) == y).sum().item()
        totale += X.size(0)

    return perdita_tot / totale, corretti / totale


@torch.no_grad()                                    # decoratore: niente gradienti qui dentro
def passo_valutazione(modello, loader, criterio, device):
    """Un'epoca di valutazione: stessi argomenti meno l'ottimizzatore, che qui
    non serve perché nessun peso viene aggiornato."""
    modello.eval()
    perdita_tot, corretti, totale = 0.0, 0, 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logit = modello(X)
        perdita_tot += criterio(logit, y).item() * X.size(0)
        corretti += (logit.argmax(dim=1) == y).sum().item()
        totale += X.size(0)

    return perdita_tot / totale, corretti / totale
```

Il primo dettaglio da notare è la moltiplicazione `* X.size(0)`. È necessaria
perché la loss restituita da PyTorch è già una media sul batch, cioè sugli
esempi che hanno appena attraversato la rete, e [la media delle medie non è la
media]{.pt-matita}.

Consideriamo, ad esempio, due batch: il primo contiene dieci esempi con un
errore medio di $1$, il secondo due esempi con un errore medio di $4$. La media
vera sui dodici esempi è $(10 \cdot 1 + 2 \cdot 4)/12 = 1{,}5$, mentre la media
delle due medie è $(1 + 4)/2 = 2{,}5$, cioè due terzi più alta del valore vero,
perché conta i due esempi del secondo batch come se fossero dieci.

Per ottenere la media corretta si moltiplica ciascuna media per il numero di
esempi del suo batch, si sommano i risultati e alla fine si divide per il
numero totale di esempi. Batch di dimensioni diverse, del resto, capitano quasi
sempre: a meno di chiedere il contrario, il `DataLoader` consegna anche
l'ultimo batch, che è più piccolo degli altri quando il numero di esempi non si
divide in batch tutti uguali.

Il secondo dettaglio è la riga `@torch.no_grad()`, scritta sopra la seconda
funzione. In Python una riga che comincia con la chiocciola è un decoratore:
avvolge la funzione che la segue e ne cambia il comportamento senza toccarne
il corpo.

In questo caso il decoratore impedisce ad autograd, il «registratore» della
sezione [sui tensori](tensori.md), di registrare il grafo computazionale
dentro la funzione. Il grafo serve a ripercorrere i calcoli all'indietro, e in
valutazione non è necessario, perché nessun peso viene corretto. Lo stesso
effetto si otterrebbe con il blocco `with torch.no_grad():`, scritto dentro la
funzione attorno a tutto il corpo oppure fuori, attorno a ogni chiamata, dove
però lo si può dimenticare. Con il decoratore la funzione *è* una valutazione
per costruzione, e non può essere usata per altro.

## Il punto d'ingresso

`train.py` è l'unico file che si lancia dal terminale, e l'unico che stabilisce
i valori concreti dell'esperimento. Tutto ciò che potrebbe cambiare da un
esperimento all'altro diventa un argomento della riga di comando.

Leggendo il file si incontrano due nomi di cui non si vede il codice,
`data_setup.crea_dataloader` e `model_builder.CNNSemplice`. Vengono da due
degli altri file del progetto, quelli che costruiscono i `DataLoader` e il
modello. Il primo raccoglie il codice della sezione
[sui dati](dati-su-misura.md); il secondo contiene un `nn.Module` come quello
della sezione [sui moduli](moduli.md), con una rete convoluzionale al posto dei
soli strati `nn.Linear` (CNN, nel nome, è la sigla inglese di rete
convoluzionale).

Le convoluzioni sono spiegate più avanti, nella {doc}`sezione sulle reti
convoluzionali </DeepLearning/reti-convoluzionali>`; per ora basta sapere che
`CNNSemplice` è un modulo che trasforma immagini in punteggi. Ed è proprio
questo lo scopo della divisione in file: `train.py` non ha bisogno di sapere
come sono fatti all'interno la funzione e il modello, e si limita a chiamarli
per nome.

```{code-block} python
:class: pt-non-eseguibile

# train.py
import argparse
import torch
from torch import nn

import data_setup, engine, model_builder, utils

def main() -> None:
    p = argparse.ArgumentParser(description="Addestra un classificatore di immagini.")
    p.add_argument("--dati", type=str, required=True,
                   help="cartella con addestramento/ e test/")
    p.add_argument("--epoche", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--unita-nascoste", type=int, default=128)
    p.add_argument("--seme", type=int, default=42)
    p.add_argument("--uscita", type=str, default="modelli/modello.pt")
    args = p.parse_args()

    utils.fissa_seme(args.seme)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, test_loader, classi = data_setup.crea_dataloader(
        radice=args.dati, batch_size=args.batch)

    modello = model_builder.CNNSemplice(
        unita_nascoste=args.unita_nascoste, n_classi=len(classi)).to(device)

    criterio = nn.CrossEntropyLoss()
    ottimizzatore = torch.optim.Adam(modello.parameters(), lr=args.lr)

    for epoca in range(args.epoche):
        pt, at = engine.passo_addestramento(modello, train_loader, criterio,
                                            ottimizzatore, device)
        pv, av = engine.passo_valutazione(modello, test_loader, criterio, device)
        print(f"epoca {epoca+1:>2}/{args.epoche} | "
              f"train perdita {pt:.4f} acc {at:.3f} | "
              f"test perdita {pv:.4f} acc {av:.3f}")

    utils.salva_modello(modello, ottimizzatore, args.epoche, args.uscita,
                        classi=classi, argomenti=vars(args))

if __name__ == "__main__":      # eseguito solo se si lancia questo file
    main()
```

I valori arrivano dal terminale al programma attraverso `argparse`, la parte
di Python che legge le parole scritte dopo il nome del file e le consegna al
codice sotto forma di numeri e di testo. Ogni `add_argument` dichiara un
argomento: il nome con cui lo si richiama nel comando (`--lr`), il tipo del
valore e il valore che si usa quando nessuno lo specifica. Fra questi ultimi
compare `1e-3`, la notazione con cui i programmi scrivono $0{,}001$: si legge
«uno per dieci alla meno tre», cioè uno diviso mille. Ogni esperimento,
quindi, si lancia dal terminale con una riga:

```bash
python train.py --dati dati/ --epoche 20 --lr 0.001
python train.py --dati dati/ --epoche 20 --lr 0.0001 --unita-nascoste 256
```

`````{tab} Elementare
La riga `if __name__ == "__main__":` è la più misteriosa del codice, ma la sua
spiegazione è semplice. Dice: «esegui `main()` soltanto se qualcuno ha lanciato
direttamente questo file, e non se un altro file è venuto a prendere qualcosa
da qui». Senza questa riga, un altro programma che apre `train.py` per riusarne
una funzione farebbe partire un intero addestramento, senza che nessuno l'abbia
chiesto.

La riga ha anche uno scopo più concreto: evitare il tranello degli aiutanti del
`DataLoader`, già incontrato nella sezione [sui dati](dati-su-misura.md). In
alcuni sistemi ogni aiutante, appena assunto, rilegge da capo il file da cui è
nato: succede su Windows e macOS, e da Python 3.14 anche su Linux. Senza quella
riga ogni aiutante farebbe ripartire l'addestramento, e Python fermerebbe tutto
con un errore.

Passare le impostazioni dal terminale va bene finché sono poche. Quando
diventano quaranta, con dei vincoli fra l'una e l'altra (se il modello è
questo, quell'altra impostazione non ha senso) e con valori che cambiano da un
computer all'altro, la riga da scrivere diventa lunghissima. A quel punto le
impostazioni si scrivono tutte in un file a parte, il **file di
configurazione**, che si conserva insieme al codice. Il file le ricorda meglio
della cronologia del terminale: la cronologia appartiene a una sola macchina e
a un solo utente, e col tempo perde le righe più vecchie, mentre il file resta
e chiunque può rileggerlo.

L'ultima riga di `main()` non salva soltanto i pesi: nello stesso file
finiscono i nomi delle classi, tutte le impostazioni con cui è stato lanciato
l'esperimento e la memoria dell'ottimizzatore vista nella sezione sul
[training loop](addestramento.md). È questo salvataggio a distinguere un
modello utile da un file misterioso. Con i soli pesi, fra sei mesi quel `.pt`
non direbbe né che cosa predice, né come è stato ottenuto, né da dove
ripartire.

Nel file, però, devono finire soltanto numeri e parole, cioè biglietti e non
congegni. Un biglietto lo può leggere chiunque lo trovi; un congegno, per dire
qualcosa, deve essere messo in funzione.

Un file salvato da PyTorch può contenere un congegno, cioè delle istruzioni, e
aprirlo significa eseguirle sul proprio computer: bisogna quindi fidarsi di chi
l'ha spedito. Per questo, da qualche versione, PyTorch apre un file di questo
tipo prendendo soltanto i numeri e le parole, e si ferma davanti a tutto il
resto. Va oltre solo se la riga che apre il file dichiara esplicitamente che di
quel file ci si fida. Le impostazioni, di conseguenza, finiscono nel file come
un semplice elenco di nomi e valori.
`````

`````{tab} Superiore
`argparse` fa parte della libreria standard, e per un progetto singolo basta.
Quando la configurazione cresce (decine di parametri, combinazioni annidate,
varianti per ambiente), si passa a un sistema di configurazione basato su file
(`YAML` più `dataclass`, oppure Hydra). L'intera configurazione diventa così un
artefatto versionabile, e non più una stringa nella cronologia della shell: si
conserva accanto a codice, dati e modello, come nella sezione [dal notebook
alla produzione](../MLOps/dal-notebook-alla-produzione.md).

Da PyTorch 2.6 `torch.load` usa `weights_only=True` come default: un file che
contiene oggetti Python arbitrari va quindi ricaricato con
`weights_only=False`. È preferibile, però, salvare nel file soltanto tipi
elementari, ed è per questo che `train.py` passa `vars(args)`, un dizionario di
stringhe e numeri, e non un `Namespace`.
`````

La funzione di salvataggio raccoglie ciò che serve per riprendere il lavoro: i
pesi, lo stato dell'ottimizzatore, l'epoca raggiunta, i nomi delle classi e la
configurazione. Un file con questo contenuto si chiama **checkpoint**.

```python
# utils.py
import pathlib, torch

def salva_modello(modello, ottimizzatore, epoca, percorso, classi, argomenti):
    """Un checkpoint completo: per *usare* il modello e per *riprendere* il lavoro."""
    percorso = pathlib.Path(percorso)
    percorso.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pesi": modello.state_dict(),
                "ottimizzatore": ottimizzatore.state_dict(),
                "epoca": epoca,
                "classi": classi,
                "config": argomenti}, percorso)
```

Nei modelli che si scaricano già addestrati, delle cinque voci salvate nel file
di solito mancano `"ottimizzatore"` ed `"epoca"`. È la distinzione vista nella
sezione [sul training loop](addestramento.md): senza lo stato
dell'ottimizzatore il file permette di usare il modello, ma non di riprendere
l'addestramento.

```{figure} ../figures/salvare-e-ricaricare.svg
:name: fig-serializzazione
:alt: "Tre colonne. A sinistra il modello vivo, l'architettura in memoria con i suoi pesi. Una sola freccia, torch.save, porta al centro, dove c'è il file salvato con dentro cinque voci: pesi, stato dell'ottimizzatore, epoca, nomi delle classi e configurazione, e dentro la configurazione anche il seme. Dal file partono invece due frecce verso destra, e vanno a due riquadri numerati: prima la configurazione, che serve a ricostruire il modello vuoto, poi i pesi, che si caricano dentro quel modello. Sotto, la riga che riassume: un gesto per salvare, due per ricaricare."
:width: 96%

Salvare i soli pesi non basta, perché nel file finisce soltanto un elenco di
numeri. Per rimetterli al loro posto serve un modello con la stessa struttura
di quello di partenza, e per questo la configurazione va salvata insieme ai
pesi.
```

Il salvataggio sembra facile: parte da un modello in memoria e ne ricava dei
numeri. Il ricaricamento deve fare il percorso inverso, ma i numeri da soli
non dicono in quale forma vanno rimessi. Questa asimmetria, illustrata nella
{numref}`fig-serializzazione`, è una causa frequente di errori quando si
ricarica un modello. Per questo motivo [la configurazione viaggia nello stesso
file dei pesi]{.pt-matita}, e contiene anche il seme, che della configurazione
è una voce come le altre.

In codice il ricaricamento si compone di due passaggi, la ricostruzione del
modello a partire dalla configurazione e il caricamento dei pesi:

```{code-block} python
:class: pt-non-eseguibile

# utils.py (continua)
import model_builder

def carica_modello(percorso, device="cpu"):
    """Il gesto inverso: ricostruisce il modello e ci rimette i pesi."""
    stato = torch.load(percorso, map_location=device)  # solo tipi elementari
    modello = model_builder.CNNSemplice(
        unita_nascoste=stato["config"]["unita_nascoste"],
        n_classi=len(stato["classi"])).to(device)
    modello.load_state_dict(stato["pesi"])
    return modello.eval(), stato["classi"]
```

L'argomento `map_location` indica dove collocare i tensori durante la lettura:
senza di esso, un file salvato da una scheda grafica non si apre su una
macchina che non ne ha una. La funzione restituisce il modello già in
`eval()`, pronto a fare predizioni. Per riprendere l'addestramento servono
invece anche `stato["ottimizzatore"]` e `stato["epoca"]`, come nella sezione
sul training loop.

## Riproducibilità: fissare il caso

Un risultato che cambia a ogni esecuzione, e che nessuno può riottenere
identico, non si può controllare. Le istruzioni minime per fissare il caso
stanno in poche righe, raccolte nella prima funzione che `train.py` chiama,
prima ancora di costruire il modello e i `DataLoader`. L'ordine conta: se il
caso si fissa dopo aver inizializzato i pesi, i pesi iniziali sono già stati
estratti, e non si è fissato niente.

Il seme è quello incontrato nella {doc}`sezione su NumPy </Python/numpy>`:
il numero da cui parte la formula che produce una sequenza che *sembra*
casuale. Con lo stesso seme la formula parte dallo stesso punto e produce la
stessa sequenza, e l'addestramento riceve quindi gli stessi pesi iniziali e lo
stesso ordine di mescolamento dei dati. Sulla stessa macchina e con le stesse
versioni delle librerie si ottiene così lo stesso risultato, con un'eccezione:
le ultime cifre di alcuni calcoli eseguiti su una scheda grafica possono
variare, e un addestramento lungo può amplificare queste differenze fino a
produrre pesi finali diversi.

Le righe sono tre perché ogni libreria ha la propria sequenza, e il seme va
fissato per tutte: per quella di Python, per quella di NumPy (che molte
librerie di dati usano) e per quella di PyTorch, che con una sola riga fissa il
seme del processore e di tutte le schede grafiche insieme.

```python
# utils.py
import random
import numpy as np
import torch

def fissa_seme(seme: int = 42) -> None:
    random.seed(seme)             # librerie standard
    np.random.seed(seme)          # NumPy
    torch.manual_seed(seme)       # PyTorch: processore e schede grafiche
```

`````{tab} Elementare
Il seme indica da quale foglio di estrazioni leggere i numeri, e quel foglio è
già scritto, riga per riga. Chi riparte dallo stesso foglio, quindi, pesca gli
stessi numeri nello stesso ordine, e rifà lo stesso esperimento fino allo
stesso numero finale.

Un foglio solo, però, può essere fortunato, e allora non basta a dire se il
modello è buono. Non basta nemmeno a dire se una modifica l'ha migliorato. Se
cambi il learning rate, il modello percorre un'altra strada anche con lo stesso
foglio, e una piccola differenza nel risultato può dipendere dal foglio più che
dal learning rate. Per saperlo rifai la prova con tre o cinque fogli diversi e
confronti le medie, e magari guardi anche quanto i valori oscillano da un
foglio all'altro.

[Nessun foglio garantisce le ultime cifre]{.pt-matita}. Una somma lunga,
eseguita in ordini diversi, dà totali diversi anche senza nessun errore: basta
che a ogni passaggio il risultato venga arrotondato. Prendi un conto in banca
che registra i centesimi e matura quattro decimi di centesimo di interessi al
giorno. Se gli interessi vengono accreditati giorno per giorno, ogni volta
spariscono nell'arrotondamento, e dopo un anno il saldo è quello di partenza.
Se invece prima si sommano fra loro, fanno un euro e quarantasei (quattro
decimi di centesimo per trecentosessantacinque giorni), e il saldo cresce. Gli
stessi numeri, raggruppati in un altro modo, danno un totale diverso.

Una scheda grafica lavora proprio così: divide la somma fra migliaia di calcoli
che avvengono nello stesso momento, ciascuno consegna il suo risultato appena
ha finito, e il primo a consegnare non è sempre lo stesso. Le differenze che ne
nascono stanno nelle ultime cifre, e sono molto più piccole di quelle del conto
in banca. Le somme di un addestramento, però, sono milioni, e alla fine due
esecuzioni dello stesso codice, con lo stesso seme e sulla stessa macchina,
non danno più lo stesso numero fino all'ultima cifra.

Per questo esistono due interruttori. Il primo,
`torch.use_deterministic_algorithms(True)`, impone che le somme si facciano
sempre nello stesso ordine. Il secondo, `torch.backends.cudnn.benchmark`, va
lasciato spento, com'è in partenza. Se lo si accende, la macchina prova più
modi di eseguire lo stesso calcolo e tiene il più veloce; quale modo vinca
dipende dalle condizioni della scheda quella sera, e la gara conviene soltanto
se poi lo stesso calcolo si ripete identico mille volte.

Con tutti e due gli interruttori i numeri tornano uguali fino all'ultima cifra.
Sulla scheda grafica, però, serve anche un'impostazione in più per le
moltiplicazioni, scritta fuori dal programma in una variabile d'ambiente: senza
di essa, il primo interruttore ferma tutto alla prima moltiplicazione. Avere
numeri identici a ogni esecuzione ha poi due conseguenze. Per alcune operazioni
la versione che somma sempre nello stesso ordine non esiste, e il programma si
ferma segnalandolo; il resto del programma, invece, diventa più lento. È un
compromesso che si accetta quando si cerca un errore e bisogna essere sicuri
che fra due esecuzioni cambi soltanto la modifica fatta.

Restano gli aiutanti che preparano i vassoi. PyTorch consegna da sé a ciascuno
di loro un foglio diverso, e sempre lo stesso da una sera all'altra: così i
ritagli e le specchiature cambiano da un aiutante all'altro, ma si ripetono
uguali a ogni esecuzione.

Un generatore di numeri casuali creato nel tuo codice, invece, è un foglio che
PyTorch non conosce. Se lo prepari una volta sola, fuori dalla parte che
costruisce il singolo esempio, ogni aiutante ne riceve una fotocopia e la legge
dalla prima riga: tutti pescano gli stessi numeri nello stesso ordine, e i
vassoi si somigliano tutti. Il rimedio è dare a ciascun aiutante il suo foglio,
scritto nel momento in cui comincia a lavorare.

Anche un'estrazione importante, come la divisione dei dati, merita un foglio
tutto suo. Se pesca dal foglio comune, basta che qualcuno aggiunga
un'estrazione prima della sua perché tutte le righe scalino di un posto, e la
divisione cambia senza che nessuno l'abbia toccata. Fra versioni diverse delle
librerie, poi, o fra macchine diverse, nemmeno lo stesso seme garantisce gli
stessi numeri: per questo chi riporta un risultato scrive anche con quali
versioni l'ha ottenuto.
`````

`````{tab} Superiore
[Fissare i semi rende riproducibile la sequenza pseudocasuale, ma non basta a
garantire risultati bit-identici su GPU]{.pt-matita}. Molti kernel CUDA usano
infatti riduzioni atomiche, il cui ordine di somma varia da un'esecuzione
all'altra, e in virgola mobile l'addizione non è associativa. Il determinismo
completo va quindi richiesto esplicitamente, con un costo in prestazioni:

```{code-block} python
:class: pt-non-eseguibile

torch.use_deterministic_algorithms(True)   # errore se un'op non ha versione deterministica
torch.backends.cudnn.benchmark = False     # niente autotuning degli algoritmi
# e, per cuBLAS, la variabile d'ambiente CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Con `cudnn.benchmark = True` (spento di default, si accende per le
prestazioni) cuDNN prova più algoritmi di convoluzione e sceglie il più
veloce per quella forma di input. Accenderlo conviene quando le forme sono
costanti ed è controproducente quando cambiano di continuo; in entrambi i casi
la scelta dell'algoritmo non è deterministica.

Anche i `DataLoader` con più worker richiedono attenzione, ma non per i tre
generatori visti prima, che il loader stesso inizializza, uno per worker, a
partire dal seme globale. `generator` e `worker_init_fn` servono invece per gli
oggetti che il loader non conosce: tipicamente un `np.random.Generator`
costruito al caricamento del modulo, che altrimenti viene copiato identico in
ogni processo.

`fissa_seme` è soltanto il minimo indispensabile. Le estrazioni che non devono
dipendere dallo stato globale ricevono un generatore esplicito
(`torch.Generator().manual_seed(seme)` passato a `random_split`,
`np.random.default_rng(seme)` al posto di `np.random.seed`). Inoltre l'ordine
di iterazione degli insiemi di stringhe dipende da `PYTHONHASHSEED`, che va
fissato nell'ambiente prima di avviare l'interprete.

Nemmeno con queste precauzioni il risultato è garantito fra versioni di
PyTorch, fra commit o fra piattaforme, come dice esplicitamente la
documentazione di PyTorch (*Reproducibility*). Per questo chi pubblica una
tabella di risultati indica anche le versioni con cui l'ha prodotta. Nella
pratica della ricerca si punta allora alla **riproducibilità statistica**, cioè
alla stessa distribuzione di risultati su più semi, e si riserva il determinismo
bit-a-bit ai casi in cui serve, come il debugging di una regressione.
`````

## Quando *non* modularizzare

Il consiglio che si sente più spesso è di modularizzare, ma si può anche
modularizzare troppo presto. Un'idea di cui non si sa ancora se funzioni non ha
bisogno di cinque file, di un parser degli argomenti e di una struttura di
oggetti: ha bisogno di essere provata in venti minuti. La divisione in moduli
(qui i file del progetto, non i moduli della rete) [conviene quando qualcosa
comincia a ripetersi, e non prima]{.pt-matita}.

La regola pratica è quella delle **tre volte**: la prima volta il codice si
scrive nel notebook; la seconda lo si copia e incolla, borbottando; la terza se
ne estrae una funzione. Il numero conta meno del borbottio, che è il vero
segnale, e l'unità da estrarre è piccola: una funzione, non un file.

I file vengono dopo: ciascuno nasce quando le funzioni che contiene formano un
compito a sé, come preparare i dati, costruire il modello o addestrarlo. Il
passaggio, poi, non è mai tutto o niente. Si può, ad esempio, continuare a
usare il notebook per esplorare e importarvi `engine.py`, così da avere i
vantaggi di entrambi: i grafici e le prove rapide nel notebook, la logica
stabile e testabile nei file.

Cinque file, un comando lanciato dal terminale e un seme fissato sono il minimo
perché un esperimento smetta di essere un ricordo.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il notebook è una cucina di prova, lo script è la ricetta scritta. Il
  segnale che è ora di passare dall'uno all'altro è sempre lo stesso: "sto
  rilanciando la stessa cosa cambiando soltanto un numero".
- Il progetto è diviso in cinque file, uno per compito: i dati, il modello,
  il ciclo di addestramento, le funzioni di servizio e il file che si lancia.
  Il file del ciclo di addestramento non contiene nulla di specifico dei dati
  o del modello, e per questo si riusa in ogni progetto di classificazione.
- Quando si sommano gli errori medi di più batch, ciascuno va pesato per il
  numero di esempi che contiene, perché la media delle medie non è la media.
- Tutto ciò che cambia da un esperimento all'altro si passa dal terminale,
  senza modificare il codice: così ogni esperimento è una riga. Quando le
  impostazioni diventano tante, si scrivono in un file di configurazione, che
  resta.
- Nel file salvato vanno i pesi, i nomi delle classi, la configurazione e la
  memoria dell'ottimizzatore: con i soli pesi, fra sei mesi quel file non
  direbbe né che cosa predice, né come è stato ottenuto, né da dove ripartire.
- Fissare il seme serve a rifare lo stesso esperimento, ma fra versioni o
  macchine diverse non basta, e su una scheda grafica le cifre tornano uguali
  fino all'ultima solo con i due interruttori, che rallentano il programma.
  Per dire che una modifica ha migliorato il modello, o che il modello è
  buono, si ripete la prova con tre o cinque semi diversi e si confrontano le
  medie.
- Non dividere il codice in file troppo presto: vale la regola delle tre
  volte.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il notebook è un laboratorio (stato implicito, ordine di esecuzione
  invisibile), lo script è un prodotto (un punto d'ingresso, tutto
  dichiarato). Il segnale per passare dall'uno all'altro è: "sto rilanciando
  la stessa cosa cambiando soltanto un numero".
- La divisione adottata è in cinque file, `data_setup`, `model_builder`,
  `engine`, `utils` e `train`, dove `engine` contiene il training loop,
  indipendente da dati e modello.
- Nell'accumulo delle metriche si scrive `perdita.item() * X.size(0)`, perché
  la loss di PyTorch è già una media sul batch.
- Il punto d'ingresso usa `argparse` e `if __name__ == "__main__":`; la
  seconda riga è indispensabile anche per i worker del `DataLoader` quando
  nascono per *spawn* o *forkserver*.
- Pesi, classi, configurazione e stato dell'ottimizzatore si salvano insieme:
  uno `state_dict` salvato da solo, fra sei mesi, non dice che cosa predice, e
  non permette di riprendere l'addestramento.
- Fissare i semi rende ripetibile un'esecuzione; per confrontare due
  configurazioni si ripete l'esperimento con più semi (riproducibilità
  statistica). Il determinismo bit-a-bit su GPU va richiesto a parte e riduce
  le prestazioni, e fra versioni e piattaforme diverse nulla è garantito.
- Non modularizzare troppo presto: vale la regola delle tre volte.
```
`````

La ripetibilità e la verifica servono anche nel lavoro opposto, cioè quando si
rifà l'esperimento di qualcun altro partendo da un paper, e nessuno ha
preparato né gli script né i semi. Come si procede lo descrive la sezione sul
{doc}`metodo per replicare un paper <replicare-un-paper>`.
