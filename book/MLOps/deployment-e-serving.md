---
titolo_ricerca: "Servire un modello: dal file all'API"
descrizione: "Come si porta un modello addestrato in produzione: elaborazione
  batch, online o streaming, modello dietro un'API, ottimizzazione di latenza e
  throughput."
---
# Servire un modello: dal file all'API

Un modello addestrato, in sostanza, è un file: qualche centinaio di megabyte di
numeri su un disco (i pesi che
{doc}`Dal notebook alla produzione </MLOps/dal-notebook-alla-produzione>` ha
insegnato a versionare e archiviare). Da solo il file non fa niente, come uno
spartito che nessuna orchestra suona. Metterlo in produzione vuol dire
costruirgli intorno un servizio che riceve le richieste dal mondo, esegue il
modello e restituisce la risposta, in fretta e in modo affidabile, migliaia di
volte al minuto.

{doc}`Dal notebook alla produzione </MLOps/dal-notebook-alla-produzione>` e
{doc}`Dati e pipeline </MLOps/dati-e-pipeline>` hanno reso tracciabili e
riproducibili i dati, il codice e i pesi. Il passo successivo, il quarto nodo
dell'anello, consiste nel mettere in produzione il modello, cioè nel renderlo
raggiungibile da chi ha il diritto di interrogarlo. In inglese la messa in
produzione si chiama *deployment*, mentre il lavoro di tenere attivo il
servizio, giorno dopo giorno, si chiama *serving*; nel gergo del settore le due
parole, insieme, indicano tutto il percorso che porta il modello dal file al
servizio in funzione.

Mettere in produzione un modello è un problema di ingegneria, ma anche di
aspettative: metà del lavoro consiste nel decidere *che cosa promettere* a chi
userà il servizio. Più in generale, la maggior parte del lavoro si svolge
attorno alla rete neurale, più che sulla rete stessa
{cite}`kreuzberger2023machine`.

## Batch, online, streaming

Prima di scrivere una riga di codice bisogna scegliere il **regime di
inferenza**. Si chiama *inferenza* la fase in cui il modello non impara più ma
risponde: riceve un caso e restituisce la sua previsione. Il regime è
l'organizzazione di questa fase: il modo in cui le richieste arrivano al
modello. La scelta del regime determina l'architettura e le priorità del
sistema, e perfino i suoi costi. I regimi fondamentali sono tre.

`````{tab} Elementare

I tre regimi si incontrano anche nella vita di ogni giorno: i primi due in un
panificio, il terzo in un ristorante di sushi.

Nel panificio c'è anzitutto il pane preparato in blocco. Di notte, a negozio
chiuso, il fornaio prepara in una volta sola tutto il pane che servirà il giorno
dopo. Al bancone non aspetta nessuno, quindi non importa se impiega due ore:
conta soltanto sfornarne molto. Questo è il regime *batch*: le richieste si
accumulano e vengono elaborate tutte insieme, nel momento più comodo (di notte,
offline).

C'è poi il panino preparato al momento. Un cliente entra, ordina e vuole il suo
panino *adesso*, non il giorno dopo. Qui conta la rapidità: ogni richiesta deve
ricevere risposta in pochi secondi, mentre la persona aspetta. Se la fila si
allunga, il fornaio non prepara un panino più grande, ma chiama un collega al
banco. Questo è il regime *online*: a ogni richiesta corrisponde una risposta,
data subito.

Nel ristorante di sushi, infine, c'è il nastro trasportatore: i piatti scorrono
senza sosta, e tu prendi al volo quello che passa. Nessuno «ordina» e nessuno
«finisce»: il flusso è continuo e non si ferma mai. Questo è lo *streaming*: gli
eventi (clic, transazioni, letture di sensori) arrivano senza interruzione, e il
modello li elabora mentre passano.

Fra il pane e il panino non si sceglie a caso. Il pane si prepara la notte
prima, perché il giorno dopo si vende comunque; il panino no, perché finché il
cliente non ordina non si sa che cosa metterci dentro. [Quando la risposta si
può preparare prima che serva, conviene prepararla in anticipo, e costa anche
meno]{.pt-matita}; quando dipende da chi arriva, la si prepara sul momento.

`````

`````{tab} Superiore

I tre regimi si distinguono secondo due grandezze: la latenza (il tempo che
passa fra una richiesta e la sua risposta) e il throughput (il numero di
richieste che il sistema evade in un secondo). Le due grandezze sono in
conflitto, e ogni regime ne ottimizza una sacrificando l'altra.

- **Batch (offline)**: si raccoglie un grande insieme di input e lo si elabora
  in un'unica esecuzione pianificata, di solito notturna. La latenza del singolo
  esempio è irrilevante (anche un'attesa di ore è accettabile), mentre il
  throughput si massimizza con batch molto grandi. Caso d'uso: assegnare un
  punteggio a tutti i clienti di un database per una campagna, o calcolare in
  anticipo le raccomandazioni della home page.
- **Online (sincrono)**: chi invia la richiesta resta in attesa della risposta,
  e il tempo concesso, il budget di latenza, è stretto (spesso decine di
  millisecondi). Il throughput si ottiene con la concorrenza, servendo più
  richieste contemporaneamente, eventualmente riunite in piccoli gruppi formati
  al volo, non con batch grandi. Caso d'uso: la raccomandazione calcolata nel
  momento in cui l'utente fa clic.
- **Streaming (event-driven)**: il modello elabora un flusso continuo di eventi,
  spesso raggruppati in finestre temporali scorrevoli, e produce i risultati man
  mano che gli eventi arrivano. Caso d'uso: rilevare le frodi sulle transazioni
  mentre avvengono.

A determinare la scelta sono le esigenze del prodotto, non le preferenze di chi
lo costruisce {cite}`huyen2022designing`. [Se la previsione può essere pronta
*prima* che serva, il batch è più semplice ed economico]{.pt-matita}; se dipende
da un input che esiste solo al momento della richiesta, serve il regime online.

`````

Batch e online sono i due regimi più frequenti, e {numref}`fig-mlops-serving`
li mette a confronto: al centro c'è lo stesso modello, ai due lati le priorità
sono opposte. Le due priorità hanno un nome: la **latenza** è il tempo che passa
fra la domanda e la risposta; il **throughput** è il numero di risposte che il
sistema riesce a produrre in un secondo.

```{figure} ../figures/mlops-serving.svg
:name: fig-mlops-serving
:alt: "Due schemi affiancati. A sinistra il regime batch: una pila di molte richieste entra nel modello e ne esce una pila di molte previsioni, con priorità al throughput e latenza non critica. A destra il regime online: una singola richiesta entra nel modello e ne esce una singola risposta, con priorità alla latenza bassa. In entrambi il modello carica i pesi una sola volta."
:width: 90%

Batch e online: lo stesso modello con priorità opposte. A sinistra si elabora in
blocco un gran numero di richieste, e conta quante se ne servono al secondo; a
destra si risponde subito a una richiesta per volta, e conta quanto si fa
aspettare chi l'ha inviata.
```

## Il modello dietro un'API

Nel regime online, che è il più comune e il più esigente, il modello sta dietro
l’API descritta in *Dal notebook alla produzione*: lo sportello elettronico a
cui un altro programma invia una domanda e da cui riceve la risposta, senza
sapere né dover sapere che cosa c'è dietro.

Lo sportello si trova a un indirizzo preciso, a cui si inviano le richieste.
Quell'indirizzo si chiama **endpoint**, alla lettera «il capo della linea»: se
l'API è lo sportello, l'endpoint è la targa con il numero civico.

L'indirizzo, però, non basta. Dietro lo sportello serve un computer su cui il
modello giri, e il software deve essere lo stesso su ogni computer che lo
ospita, altrimenti si ricade nel «sul mio computer funzionava». La soluzione
standard è chiudere il modello in una scatola che contiene anche tutto ciò che
gli serve per funzionare: il sistema, l'interprete Python, la versione esatta
di ogni libreria e, volendo, i pesi. Una volta sigillata la scatola, il
software al suo interno è lo stesso su qualunque computer.

Restano fuori due cose, che la scatola prende in prestito dal computer che la
ospita: il nucleo del sistema operativo e l'hardware. Ad esempio, una scatola
costruita per un tipo di processore non funziona su un altro senza un emulatore,
e per usare la scheda grafica serve il driver installato sul computer ospite,
non uno messo dentro la scatola.

Per parlarne servono tre termini, illustrati in
{numref}`fig-immagine-container-volume`. La scatola sigillata, che nessuno
modifica più, si chiama **immagine**. Una sua copia in esecuzione si chiama
**container**, ed è usa e getta: per averne un'altra basta avviare di nuovo
l'immagine. Poiché tutto ciò che il container scrive scompare insieme a lui, i
dati e i risultati che devono sopravvivere si tengono fuori, in uno spazio
collegato dall'esterno che si chiama **volume**.

```{figure} ../figures/docker-per-data-scientist.svg
:name: fig-immagine-container-volume
:alt: "Tre oggetti distinti e il loro rapporto: l'immagine, una fotografia immutabile dell'ambiente con il codice e le dipendenze; il container, un'istanza in esecuzione di quell'immagine, che si può creare e distruggere; il volume, uno spazio di memoria persistente montato nel container, che sopravvive alla sua distruzione."
:width: 96%

Tre oggetti che si confondono spesso: l'immagine non cambia, il container è usa
e getta, e tutto ciò che deve sopravvivere sta nel volume.
```

Questa distinzione rende il servizio riproducibile. Se l'immagine contiene
l'ambiente completo, la stessa identica versione del modello funziona sul
portatile di chi sviluppa e sul server di produzione, cioè sul computer sempre
acceso che risponde alle richieste degli utenti. Il container, inoltre, si può
eliminare e ricreare liberamente, e questo è utile quando si sostituisce un
modello con uno nuovo: si possono tenere attive due versioni del modello nello
stesso momento, oppure spegnere in un istante quella nuova se si comporta male.

Dietro lo sportello, invisibile a chi invia le richieste, lavora un programma
che tiene il modello caricato in memoria e gli passa le domande man mano che
arrivano: si chiama **model server**.

`````{tab} Elementare

Allo sportello di un ufficio, dietro il vetro, c'è un impiegato (il modello) che
ha una sola mansione e la svolge bene. Tu non entri nel retro a cercare fra le
pratiche: passi il tuo modulo attraverso la fessura e ti torna indietro la
risposta compilata. Lo sportello (l’API) nasconde tutto il resto, e il numero
appeso sopra la fessura, che serve a trovarlo, è l’*endpoint*.

C'è poi una regola di buon senso: l'impiegato arriva la mattina, si siede *una
volta sola* e resta al suo posto tutto il giorno. Sarebbe assurdo
se tornasse a casa e rientrasse in ufficio a ogni cliente. Con i modelli vale lo
stesso: [i pesi si caricano in memoria una volta all'avvio del servizio, non a
ogni richiesta]{.pt-matita}. Il caricamento dura alcuni secondi, e ripeterlo a
ogni richiesta aggiungerebbe ogni volta la stessa attesa.

`````

`````{tab} Superiore

[Il model server carica i pesi una volta all'avvio e li tiene in
memoria]{.pt-matita}; a ogni richiesta esegue soltanto il *forward*, in modalità
inferenza. Sopra questa logica si colloca un livello di trasporto (REST/JSON per
semplicità, oppure gRPC per la bassa latenza e i payload binari), che però è un
aspetto accessorio.

Più che esporre il servizio, il problema principale è renderlo riproducibile. Un
modello dipende da una versione precisa di PyTorch, delle librerie di
pre-processing e perfino di CUDA: è lo stesso problema del «sul mio computer
funzionava» incontrato in *Dal notebook alla produzione*, spostato
dall'addestramento al servizio. La soluzione standard è la
**containerizzazione**. Un'immagine Docker congela in un artefatto unico il
sistema, l'interprete Python, le dipendenze e, se si vuole, i pesi, che spesso
stanno invece in un archivio separato e si scaricano all'avvio. L'artefatto si
avvia allo stesso modo su qualunque host con la stessa architettura di CPU.

Il container condivide però il kernel dell'host, e per la GPU usa il driver
dell'host: l'immagine contiene le librerie CUDA ma non il driver, che deve
essere compatibile con esse. Ciò che si versiona e si distribuisce è
l'immagine, da cui ogni host avvia i propri container; l'orchestrazione di più
container (l'aumento delle repliche quando il carico cresce) è il livello
successivo, e spetta all'infrastruttura.

`````

Tolto tutto ciò che riguarda la gestione del traffico in arrivo, lo scheletro di
un servizio d'inferenza si scrive in poche righe. I passi essenziali sono tre:
caricare i pesi una volta sola, portare la rete dalla modalità di addestramento
a quella di inferenza, e disattivare il meccanismo che registra le operazioni
per calcolare i gradienti, che serve soltanto per imparare. Nell'esempio la rete
è piccola e i suoi pesi sono quelli iniziali, salvati in un file tenuto in
memoria al posto del file che l'addestramento lascerebbe su disco. La risposta,
quindi, non ha alcun valore: conta il percorso che la produce.

```python
import io

import torch
import torch.nn as nn


class MiaRete(nn.Module):  # la stessa classe usata in addestramento
    def __init__(self):
        super().__init__()
        self.strati = nn.Sequential(
            nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(16, 3),
        )

    def forward(self, x):
        return self.strati(x)


def preprocessa(richiesta: dict) -> torch.Tensor:
    """Dal JSON al tensore d'ingresso: un batch di una riga sola."""
    return torch.tensor([richiesta["x"]], dtype=torch.float32)


# al posto del file "pesi.pt" lasciato dall'addestramento, un file in memoria
torch.manual_seed(0)
file_pesi = io.BytesIO()
torch.save(MiaRete().state_dict(), file_pesi)
file_pesi.seek(0)

# Caricamento UNA VOLTA all'avvio del servizio, non a ogni richiesta
modello = MiaRete()
modello.load_state_dict(torch.load(file_pesi, map_location="cpu"))
modello.eval()             # inferenza: niente dropout, BatchNorm congelata


@torch.no_grad()           # niente autograd: meno memoria, più veloce
def predici(richiesta: dict) -> dict:
    x = preprocessa(richiesta)
    logit = modello(x)     # forward: logit grezzi, come in PyTorch
    prob = torch.softmax(logit, dim=1)
    return {
        "classe": int(prob.argmax(dim=1).item()),
        "confidenza": round(float(prob.max().item()), 3),
    }


print(predici({"x": [0.1, 0.2, 0.3, 0.4]}))
```

```text
{'classe': 0, 'confidenza': 0.356}
```

Il primo passo, il caricamento dei pesi all'avvio, è il compito del model
server. Gli altri due richiedono una riga di codice ciascuno, e sono quelli che
si dimenticano più spesso.

`````{tab} Elementare

Il secondo passo consiste nel dire alla rete che ha finito di studiare. Può
sembrare strano doverglielo dire, ma serve, perché alcune sue parti si
comportano in due modi diversi a seconda che la rete stia imparando o
rispondendo.

La prima di queste parti è il *dropout*. Mentre la rete studia, a ogni
ripetizione il dropout spegne a caso una parte dei suoi neuroni, come un
insegnante che copre a caso qualche riga del testo: è un accorgimento
dell'addestramento, e serve a impedire che la rete impari le risposte a memoria.
Quando la rete risponde, invece, deve usare tutti i neuroni.

La seconda è la *BatchNorm*, che riporta su una scala comune i numeri che la
attraversano. Per farlo guarda il gruppo di esempi che ha davanti, e ne calcola
la media e quanto i valori sono sparsi intorno a essa. Intanto, durante lo
studio, mette da parte una media di quelle medie, raccolta lungo tutto
l'addestramento. Al momento di rispondere ha davanti poche domande, spesso una
sola, troppo poche perché la loro media dica qualcosa, e deve usare quella messa
da parte. Se nessuno le dice che l'addestramento è finito, fa due danni: calcola
la scala su quel gruppo troppo piccolo, e continua ad aggiornare la sua media
con le domande che arrivano, così che il modello cambia un po’ a ogni richiesta.
Le risposte escono sbagliate, quasi sempre senza che nulla segnali l'errore:
soltanto davanti a una domanda sola, a volte, la BatchNorm si rifiuta di
calcolare la media, e almeno in quel caso l'errore si vede.

Il terzo passo consiste nello smettere di prendere appunti. Mentre impara, la
rete annota ogni operazione che esegue, perché le servirà per tornare indietro e
correggersi. Quando risponde non deve più correggere niente, e gli appunti
richiederebbero soltanto memoria e tempo a ogni richiesta: senza di essi la rete
risponde più in fretta.

`````

`````{tab} Superiore

La prima riga, `modello.eval()`, cambia la modalità dei moduli che si comportano
diversamente in addestramento e in inferenza. Il *dropout* in addestramento
azzera a caso una frazione delle attivazioni, mentre in inferenza deve lasciarle
passare tutte; la *BatchNorm* in addestramento normalizza con le statistiche del
batch corrente, mentre in inferenza deve usare le medie mobili accumulate.

Dimenticare questa riga, quasi sempre, non solleva alcuna eccezione e produce
soltanto predizioni sbagliate. L'errore si manifesta solo quando per ogni canale
resta un valore solo, come in una `BatchNorm1d` su un batch di uno o in una
`BatchNorm2d` su mappe $1\times1$ con un batch di uno: in quel caso la
statistica del batch non descrive più niente, e il modulo si rifiuta di
calcolarla. Il dropout, invece, non segnala mai nulla. C'è poi un altro effetto:
in modalità di addestramento la BatchNorm aggiorna anche `running_mean` e
`running_var` con i dati di produzione, perfino dentro `torch.no_grad()`, che
disattiva i gradienti ma non le statistiche. Il modello in memoria cambia così a
ogni richiesta, e non è più quello che è stato validato.

La seconda riga, `torch.no_grad()`, disattiva la costruzione del grafo delle
operazioni che l’*autograd* userebbe per la retropropagazione. In inferenza
quel grafo non serve, e costruirlo richiederebbe memoria e tempo a ogni
richiesta. `torch.inference_mode()` va oltre nella stessa direzione, perché
disattiva anche il version counter dei tensori; in cambio, i tensori creati in
questo modo non si possono poi usare in un calcolo di cui servano i gradienti.

Il resto del codice è il modello del capitolo PyTorch, usato per rispondere
invece che per imparare: il `forward` restituisce i *logit* grezzi, e la
`softmax` li trasforma in una distribuzione di probabilità.

`````

## Ottimizzare l'inferenza

Un servizio corretto può comunque essere troppo lento o troppo costoso. Le leve
per accelerare l'inferenza sono diverse da quelle dell'addestramento, ma hanno
un principio in comune con le
{doc}`prestazioni in PyTorch </PyTorch/prestazioni>`: meno numeri si spostano,
più il calcolo è veloce.

La prima leva è il **batching dinamico**. Qui la parola *batch* ha un
significato diverso da quello del regime batch: indica il gruppo di richieste
che il server riunisce prima di passarle al modello. Il raggruppamento serve
perché la scheda grafica che esegue i calcoli (la GPU) è progettata per eseguire
migliaia di operazioni identiche nello stesso istante, e se riceve una richiesta
per volta resta quasi inattiva. Su questa idea è costruito il
{doc}`capitolo sulle GPU </GPU/overview>`. Il server, allora, accumula per
qualche millisecondo le richieste che arrivano, ne forma un gruppo e lo passa al
modello tutto insieme. Chi è arrivato per primo aspetta qualche millisecondo in
più; in cambio, nello stesso secondo, il sistema serve molte più richieste.

Il batching dinamico ha anche un effetto che le misure dei tempi non mostrano.
Il modo in cui una libreria somma i numeri dipende dalla forma dei dati che
riceve, e qui la forma dipende da quante richieste capitano nello stesso
gruppo. Di conseguenza due richieste identiche, finite in gruppi diversi,
possono dare risultati che differiscono nelle ultime cifre
{cite}`he2025nondeterminism`. È la ripetibilità bit a bit a cui il servizio
rinuncia, come avvertiva {doc}`Dal notebook alla
produzione </MLOps/dal-notebook-alla-produzione>`. Nei modelli che generano
testo, poi, il gruppo si ricompone a ogni token, invece di restare lo stesso
fino all'ultima parola di tutti: si tratta del *continuous batching* di
{doc}`LLMOps </MLOps/llmops>`.

La seconda leva consiste nel ridurre la precisione dei numeri, cioè nello
scriverli con meno cifre. In un computer ogni informazione è fatta di cifre
binarie, i *bit*, che valgono zero o uno, e un numero con la virgola di solito
ne occupa trentadue. Scendendo a sedici bit si dimezza lo spazio occupato, e con
esso la quantità di byte da trasferire fra la memoria e il processore: i numeri
restano tanti quanti erano, ma ciascuno è più corto. Il capitolo PyTorch
chiamava questo formato `float16`; usarlo per una parte dei calcoli, e non per
tutti, è la *precisione mista* che in quel capitolo serviva ad addestrare più in
fretta.

Il guadagno dipende dalla dimensione dei gruppi. Con gruppi piccoli il collo di
bottiglia è proprio il trasferimento dei byte, e dimezzarli dimezza quasi il
tempo; con gruppi grandi il limite diventa il calcolo, e il guadagno si riduce.

In cambio si perde qualche cifra significativa, e con `float16` anche una
parte dell'intervallo: il numero più grande che si può scrivere è $65\,504$.
Dove i valori lo superano si usa il `bfloat16` del capitolo PyTorch, che
conserva l'intervallo dei trentadue bit e rinuncia a qualche cifra in più.

La terza leva porta la riduzione fino ai numeri interi: è la quantizzazione a
`int8` {cite}`jacob2018quantization`. I suoi guadagni non si sommano a quelli
della seconda leva, perché si tratta della stessa riduzione portata più avanti:
in entrambi i casi si decide quanti bit assegnare a ogni numero, e il confronto
si fa sempre con i trentadue bit di partenza. Sedici bit rendono i numeri due
volte più leggeri, otto bit quattro volte. I guadagni della quantizzazione si
combinano invece con quelli del batching, perché gruppi più grandi e numeri più
corti sono due vantaggi indipendenti.

`````{tab} Elementare

Le immagini GIF, quelle delle animazioni che circolano nelle chat, usano un
accorgimento semplice. Una foto normale può usare milioni di sfumature; una GIF
ne sceglie soltanto 256, e a ogni pixel assegna quella più vicina. I pixel
restano tutti al loro posto: sono i colori a diventare più approssimativi, e a
occhio la differenza quasi non si vede. In cambio il file pesa molto meno.

Quantizzare un modello vuol dire applicare la stessa idea ai suoi numeri:
restano tutti, ma ciascuno è scritto in modo meno preciso. Un peso può valere
qualunque numero, con molte cifre dopo la virgola. Quantizzandolo si ammettono
invece soltanto 256 valori, disposti come i gradini di una scala. Il 256 non è
scelto a caso: i computer trattano i bit a gruppi di otto, e con otto bit si
scrivono $2^8 = 256$ valori diversi. Ogni peso si sposta sul gradino più vicino,
e al suo posto si scrive il numero di quel gradino, che è un intero piccolo.

Per poter rileggere i numeri bisogna annotare due informazioni sulla scala:
quanto è alto un gradino, e quale gradino corrisponde allo zero. Per i pesi, che
sono numeri positivi e negativi, lo zero si mette a metà della scala; per numeri
che stanno tutti da una parte dello zero lo si sposta in fondo, così nessun
gradino resta inutilizzato. Nessun peso si sposta di più di mezzo gradino, e
questo è tutto l'errore che si commette.

Ogni numero passa così da trentadue bit a otto: diventa quattro volte più
leggero, spesso molto più veloce da elaborare, e appena meno preciso.

Un problema nasce quando fra i pesi ce n'è uno enorme. La scala deve arrivare
fino a lui, quindi tutti i gradini diventano più alti, e i pesi normali,
raccolti vicino allo zero, finiscono su pochi gradini. Il rimedio costa poco: si
dividono i pesi in piccoli gruppi, ognuno con i suoi gradini, invece di usare
una scala sola per tutti.

Il compromesso conviene quasi sempre: l'accuratezza cala di una frazione di
punto, e il modello funziona anche su un telefono. [«Quasi sempre» però non vuol
dire «sempre», e di quanto cali l'accuratezza si scopre soltanto misurandola su
quel modello]{.pt-matita}.

`````

`````{tab} Superiore

La forma più economica è la **quantizzazione post-training** (*PTQ*): si prende
un modello già addestrato in `float32` e se ne convertono i pesi in interi,
senza riaddestrarlo. Il meccanismo è trattato per esteso in
{doc}`Meno bit </Efficienza/meno-bit>` {cite}`jacob2018quantization`. Quella
sezione definisce la mappa affine $\hat{w} = s\,(q - z)$ fra l'intero $q$ e il
valore reale ricostruito $\hat{w}$, dove $s$ è il passo, cioè la larghezza di
un gradino, e $z$, lo *zero-point*, è il livello che rappresenta lo zero. Mostra
poi che l'errore è limitato a mezzo passo, e spiega perché il passo sia
determinato dagli elementi più estremi fra quelli che condividono la scala.

Di quella sezione si danno per acquisite due conseguenze: la granularità della
scala è la leva più economica, e nei modelli linguistici poche componenti
anomale determinano la scala per tutte le altre. Qui interessa la parte che
riguarda il servizio, cioè che cosa si scrive e che cosa si misura.

In PyTorch la quantizzazione dinamica post-training si scrive in poche righe, e
in altrettante l'esportazione verso un runtime dedicato, indipendente da
Python:

```{code-block} python
:class: pt-non-eseguibile

import torch
import torch.nn as nn

# Pesi in int8, attivazioni quantizzate al volo (dynamic quantization).
# API storica, oggi in via di sostituzione: avvisa che si migri a torchao.
modello_int8 = torch.quantization.quantize_dynamic(
    modello, {nn.Linear}, dtype=torch.qint8,
)

esempio = torch.randn(1, 784)
programma = torch.export.export(modello, (esempio,))    # il grafo, catturato
torch.onnx.export(modello, (esempio,), "modello.onnx")  # lo stesso, in ONNX
```

La `quantize_dynamic` è la variante più semplice da usare, perché non richiede
dati di calibrazione ed è adatta agli strati lineari; va usata, però, tenendo
presenti due fatti.

Il primo è che usa insieme le due forme della mappa. I pesi, in `int8` con
segno, hanno $z = 0$: è la forma *simmetrica*, il caso particolare in cui basta
la scala, che {doc}`Meno bit </Efficienza/meno-bit>` sviluppa nel resto della
sua trattazione. Le attivazioni, invece, si quantizzano al volo in interi senza
segno, con $s$ e $z$ ricalcolati su ogni batch a partire dal suo minimo e dal
suo massimo: è la forma *asimmetrica*, che non spreca livelli quando i valori
stanno quasi tutti da una parte dello zero.

Il secondo è che quell'API è in via di dismissione (il messaggio di deprecazione
rimanda a `torchao` e alla sua `quantize_`), quindi va ricontrollata a ogni
aggiornamento invece che imparata a memoria.

Per l'esportazione, invece, è cambiato il rapporto fra i due strumenti.
`torch.export` cattura il grafo del modello e lo separa dal codice Python che
l'ha addestrato; ONNX è un formato aperto con cui quel grafo si consegna a un
motore d'inferenza di terze parti. Le due strade non sono alternative, anche se
chi le ha imparate ai tempi di PyTorch 1.x le ricorda così: da PyTorch 2.9
l'esportatore ONNX passa per `torch.export` (il parametro `dynamo` vale `True`
per impostazione predefinita) e gli affida la cattura del grafo.

Ne segue, in pratica, che la traduzione in ONNX si trova in un pacchetto
separato, `onnxscript`, che `torch` non installa. In un ambiente appena
preparato la chiamata a `torch.onnx.export` solleva un `ModuleNotFoundError`, e
il rimedio è installare il pacchetto (`pip install onnxscript`), non tornare al
vecchio esportatore.

Vale infine la stessa regola della precisione mista: [la quantizzazione va
sempre misurata su un insieme di validazione]{.pt-matita}, perché il calo di
accuratezza dipende dal modello, e nessuno può garantire a priori che sia
trascurabile.

`````

## Latenza e throughput: cosa promettere

Una volta ottimizzato il servizio, resta la domanda più difficile: che cosa
promettere a chi lo userà? Le due grandezze in gioco sono ancora la latenza e il
throughput, che sono in conflitto, e per questo vanno promesse insieme.
Prima, però, bisogna decidere *quale numero* osservare, e qui il gergo tende a
confondere tre cose diverse.

Le tre cose sono quelle di qualunque promessa: la grandezza che si osserva,
l'impegno che si prende su di essa e ciò che accade se l'impegno non viene
rispettato. Una compagnia ferroviaria le ha tutte e tre: osserva il ritardo
all'arrivo, si impegna a restare sotto i cinque minuti e, se supera il limite,
rimborsa il biglietto.

La prima è la grandezza che si misura, e si chiama **SLI** (*Service Level
Indicator*), e sceglierla è già una decisione: la latenza media è un indicatore
legittimo, ma di solito è quello sbagliato, perché nasconde la coda, cioè i
pochi casi lenti, che sono quelli che l'utente nota. Al suo posto si prende un
*percentile* alto, il tempo entro cui risponde la stragrande maggioranza delle
richieste, per esempio il 99%.

La seconda è l'obiettivo che i tecnici fissano per sé stessi su quella
grandezza: «il tempo entro cui risponde il 99% delle richieste resta sotto i 200
millisecondi». Si chiama **SLO** (*Service Level Objective*).

La terza è il contratto firmato con il cliente, che si basa su quell'obiettivo e
stabilisce il rimborso se la promessa non viene mantenuta: si chiama **SLA**
(*Service Level Agreement*).

Fra le tre, quella su cui il team lavora ogni giorno è lo SLO. Un buon SLO tiene
conto di entrambe le grandezze: quanto si fa aspettare chi invia una richiesta e
quante richieste si servono ({numref}`fig-latenza-throughput`).

```{figure} ../figures/latency-vs-throughput.svg
:name: fig-latenza-throughput
:alt: "Curva che lega throughput e latenza al variare della dimensione del batch. Ingrandendo il batch il throughput cresce rapidamente e poi si appiattisce, mentre il tempo di servizio della singola richiesta continua a salire: oltre il punto in cui la capacità copre il carico non c'è più una scelta che migliori entrambi, solo un tratto in cui il guadagno di throughput vale l'attesa aggiunta."
:width: 90%

Le due grandezze sono in conflitto, a una condizione: che il sistema
stia già smaltendo le richieste alla velocità con cui arrivano. Batch grandi
servono più utenti al secondo, ma ciascuno di loro aspetta di più. (Sull'asse
verticale il throughput è misurato in token al secondo invece che in risposte al
secondo, perché la curva si riferisce a un modello che genera testo; la forma
della curva è la stessa nei due casi.)
```

Il tratto da riconoscere in {numref}`fig-latenza-throughput` è quello piatto, a
destra: oltre quel punto l'attesa continua ad allungarsi, mentre la capacità non
cresce più. La curva non indica il punto in cui fermarsi: lo indica l'obiettivo
che il team si è dato (lo SLO), e per questo lo SLO si sceglie prima.

La curva, da sola, trae in inganno, e per questo va chiarita la condizione a cui
vale: che il sistema stia già smaltendo le richieste alla velocità con cui
arrivano. Il tempo
segnato sull'asse orizzontale è la latenza *di servizio*: il tempo che il
modello impiega a rispondere quando arriva il turno della richiesta. L'utente,
però, vive un'attesa che comprende anche il tempo passato in fila, e la fila
nella curva non compare.

Se si tiene conto della fila, le situazioni possibili sono tre. Finché la
capacità del servizio non copre il carico, cioè finché le richieste arrivano più
in fretta di quanto vengano evase, la fila cresce senza limite, e ingrandire il
gruppo migliora entrambe le grandezze: aumenta il throughput e accorcia
l'attesa. Quando la capacità supera il carico comincia il compromesso vero: un
gruppo più grande serve qualche richiesta in più, ma allunga anche l'attesa. Nel
tratto piatto della curva, infine, la capacità non cresce più, e si allunga
soltanto l'attesa. Per questa ragione, in un servizio molto sollecitato, il
batching dinamico è spesso l'unica configurazione stabile.

`````{tab} Elementare

Torniamo al forno del panificio, questa volta di giorno, con il negozio aperto
e la fila di clienti davanti al bancone. Di notte nessuno aspettava il pane;
ora, invece, l'attesa è il problema principale. Un'infornata da una sola
pagnotta richiede mezz'ora, quindi il forno ne sforna due all'ora; un'infornata
da cento richiede quaranta minuti, un po’ di più, ma consegna centocinquanta
pagnotte all'ora. I clienti che entrano nel negozio sono sessanta all'ora, e
ciascuno compra una pagnotta.

Con infornate da una pagnotta la fila non smette mai di allungarsi: ogni ora
entrano sessanta persone e ne escono due, quindi nel negozio se ne accumulano
cinquantotto in più, e chi arriva alle undici aspetta più di chi è arrivato
alle dieci, senza fine. Con infornate da cento, che producono centocinquanta
pagnotte all'ora contro sessanta clienti, la fila si smaltisce e nessuno
aspetta più di due infornate. La singola infornata è più lenta, eppure, passati
i primi clienti, tutti aspettano meno.

In sintesi, finché il forno non riesce a stare al passo con i clienti,
ingrandire l'infornata migliora tutto. Quando il forno sta al passo, ingrandirla
ancora fa sfornare qualcosa in più ma fa anche aspettare di più, e spetta al
fornaio decidere se il compromesso conviene. Oltre una certa misura, infine, il
forno non sforna nemmeno una pagnotta in più, e l'attesa si allunga soltanto.

Resta da capire quale tempo promettere, e un ufficio postale mostra perché la
media non va bene. Su cento clienti, ottanta escono dall’ufficio due minuti dopo
esserci entrati, quindici dopo dieci minuti, e cinque restano bloccati per
quaranta minuti. Sono tempi misurati dall'ingresso all'uscita, fila compresa,
cioè l'attesa che vive davvero chi aspetta. L’attesa media è $(80 \times 2 + 15
\times 10 + 5 \times 40)/100 = 5{,}1$ minuti. Eppure nessuno aspetta cinque
minuti: chi entra alla posta aspetta due minuti, oppure dieci, oppure quaranta.
[La media è un numero che non descrive l'esperienza di nessuno dei
presenti]{.pt-matita}.

Quello che conta è la promessa sul *caso quasi peggiore*. Con gli stessi numeri
si può dire che «novantacinque clienti su cento sono serviti entro dieci
minuti», ed è un'affermazione verificabile, perché gli ottanta serviti in due
minuti più i quindici serviti in dieci fanno novantacinque. Restano fuori i
cinque sfortunati, e sono loro il problema del direttore dell'ufficio. Potrebbe
aprire dieci sportelli e far uscire tutti in due minuti, ma non lo fa, perché
dieci impiegati costano.

Quei cinque su cento sono anche il margine del direttore. Finché in una
settimana i clienti rimasti fuori dalla promessa sono meno di cinque su cento,
può permettersi di provare una novità allo sportello; quando il margine è
esaurito, smette di sperimentare e si dedica a sistemare ciò che già esiste.

I cinque clienti lenti pesano più di quanto sembri, perché raramente una pratica
si sbriga a un solo sportello. Se ne servono tre, basta che uno dei tre sia
lento perché la pratica si allunghi. Con cinque casi lenti su cento a ogni
sportello, i tre sportelli vanno tutti bene soltanto per ottantasei persone su
cento ($0{,}95 \times 0{,}95 \times 0{,}95$), e le altre quattordici
incontrano almeno un ritardo. Con i modelli succede lo stesso, perché una
richiesta passa quasi sempre per più servizi (quello che legge i dati, quello
che calcola le feature, quello che fa la predizione): i tre sportelli sono loro.

Per questo, con i modelli, non si promette il tempo medio, ma il tempo entro cui
risponde la *stragrande maggioranza* delle richieste, e quel «novantacinque su
cento entro dieci minuti» ha un nome: percentile. La **p95** è il
tempo entro cui è servito il 95% delle richieste: su venti richieste, una sola
impiega di più. La **p99** lascia fuori una richiesta su cento. La scelta del
percentile da adottare come obiettivo è una questione di severità: la p99 è più
difficile da rispettare, perché lascia fuori cinque volte meno persone della
p95.

`````

`````{tab} Superiore

La latenza si descrive con i suoi percentili, non con la media. La p50 (la
mediana) è il tempo entro cui risponde metà delle richieste; la p95 e la p99
sono i tempi entro cui ne risponde rispettivamente il 95% e il 99%. A governare
l'esperienza reale sotto carico è la *coda* della distribuzione (la p99 o la
p99,9): in un sistema che compone più servizi, infatti, anche una piccola
frazione di richieste lente si propaga e degrada l'insieme.

Una richiesta che attraversa più chiamate è lenta se almeno una di esse è lenta.
Se le chiamate sono $k$, indipendenti, e ciascuna è lenta con probabilità $p$,
la richiesta è lenta con probabilità $1-(1-p)^k$. Ad esempio, con $p = 0{,}05$ e
$k = 3$ la probabilità è del 14%; con $p = 0{,}01$ e $k = 100$ chiamate in
parallelo è del 63% {cite}`dean2013tail`.

[Uno SLO serio si scrive sui percentili alti]{.pt-matita}: «p99 sotto i 200
ms», non «latenza media 80 ms», che nasconde la coda.

Uno SLO del $99{,}9\%$ definisce anche il suo complemento, il **budget
d'errore** (*error budget*): la frazione $1 - 0{,}999$ degli eventi della
finestra può violare la soglia, cioè una richiesta su mille, oppure $43{,}2$
minuti di indisponibilità su trenta giorni. La velocità con cui il budget si
consuma è data dal *burn rate*, il rapporto fra il tasso di
violazioni osservato e $1-\text{SLO}$: un burn rate di 10 esaurisce il budget
del mese in tre giorni. Dal budget discende una politica dei rilasci, ed è
questa la ragione per cui lo SLO si scrive: finché resta budget si rilasciano
nuove versioni; quando il budget è esaurito, si congelano i rilasci e si lavora
sull'affidabilità.

Il secondo numero da promettere è il throughput sostenibile, in richieste al
secondo. A legarlo alla latenza è la legge di Little: il numero medio di
richieste presenti nel sistema è uguale al tasso di arrivo moltiplicato per il
tempo medio di permanenza, qualunque sia la distribuzione, purché il sistema sia
stabile. In formula, $L = \lambda W$. È la stessa legge del
{doc}`capitolo sulle GPU </GPU/overview>`.

Consideriamo un esempio: arrivi poissoniani, un solo server con tempi di
servizio esponenziali di tasso $\mu$, e la fila servita in ordine d'arrivo (la
coda M/M/1 FIFO). In questo caso il tempo di permanenza è esponenziale di
parametro $\mu-\lambda$, quindi $W = 1/(\mu-\lambda)$ e $p_{99} = \ln(100)\,W
\approx 4{,}6\,W$, risultato che vale solo se $\rho = \lambda/\mu < 1$. Con
$\mu = 100$ richieste al secondo, $W$ vale 20 ms per $\lambda=50$, 100 ms per
$\lambda=90$ e un secondo per $\lambda=99$. La latenza, dunque, cresce
lentamente finché il carico è basso, esplode in prossimità di $\rho=1$, e da
quel valore in poi non si assesta più: la fila cresce finché dura il carico.

Il batching cambia il modello di coda, perché il server lavora a gruppi (è una
coda a servizio di gruppo), e produce due effetti opposti. Da un lato alza la
capacità, cioè $\mu$, e allontana così il punto di saturazione; dall'altro fa
aspettare ogni richiesta finché il suo gruppo non si chiude (perché è pieno, o
perché è passato il tempo massimo di raccolta), e poi per tutta la durata
dell'elaborazione del gruppo. Finché la capacità non copre il carico prevale il
primo effetto, e un gruppo più grande migliora entrambe le grandezze; oltre
quel punto prevale il secondo, e batch più grandi alzano il throughput ma
allungano la p99 (sono le tre situazioni della curva).

Il terzo numero è economico: il **costo per richiesta**, che spesso è il vero
vincolo del progetto. Con il batching una richiesta non occupa l'hardware da
sola, quindi il suo costo è il prezzo orario diviso per il numero di richieste
servite in un'ora: $c = \text{prezzo orario}/(3600\,X)$, dove $X$ è il
throughput in richieste al secondo. Moltiplicare il prezzo per il tempo di
calcolo della singola richiesta sovrastimerebbe il costo di un fattore pari
alla dimensione del gruppo (a gruppi pieni e server sempre occupato), ed è per
questo che il batching abbassa il costo. Un modello che rispetta lo SLO, ma
costa dieci volte più del dovuto per ogni richiesta, non si può mettere in
produzione {cite}`huyen2022designing`.

`````

Resta infine una cautela, che riguarda *come* si sostituisce un modello con uno
nuovo senza guastare niente. Non si spegne la versione vecchia per accendere la
nuova sperando che tutto vada bene: si procede per passi, prima con due gradi di
esposizione al pubblico e poi con un confronto.

Il primo grado non espone nessuno. In modalità *shadow*, cioè «in ombra», la
nuova versione riceve una copia delle richieste reali e produce le sue risposte,
che però non arrivano a nessun utente: si conservano e si confrontano con quelle
della versione vecchia.

Il secondo grado espone pochi utenti. In un rilascio *canary* la nuova versione
risponde davvero, ma soltanto a una piccola frazione delle richieste, e la quota
si allarga solo se le metriche restano buone. Il nome viene dal canarino che i
minatori portavano sottoterra perché avvertiva il gas prima di loro.

Il terzo passo è un esperimento. Un test *A/B* assegna gli utenti a caso alle
due versioni, nelle proporzioni scelte, e confronta una metrica fissata in
anticipo. Shadow e canary stabiliscono anzitutto se la versione nuova si può
servire senza danni; il test A/B stabilisce se è migliore.

Le tre pratiche tornano in
{doc}`Sorvegliare un modello vivo </MLOps/monitoring-e-drift>`, che mostra a
quale domanda risponde ciascuna. Applicano al serving la prudenza che l'anello
MLOps chiede a ogni tappa: misurare prima di fidarsi.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- L'inferenza è la fase in cui il modello risponde invece di imparare, e si può
  organizzare in tre modi: tutte le richieste insieme, nel momento più comodo
  (il pane sfornato di notte); una richiesta per volta, mentre qualcuno aspetta
  (il panino preparato al momento); oppure su un flusso che non si ferma mai (il
  nastro del sushi).
- Il modello sta dietro uno sportello, e chi lo interroga non sa e non deve
  sapere che cosa c'è dietro. Come l'impiegato si siede allo sportello una volta
  sola, la mattina, così i pesi si caricano all'avvio del servizio, non a ogni
  richiesta.
- Perché dietro lo sportello funzioni lo stesso software su ogni computer, il
  modello si chiude in una scatola sigillata che contiene tutto il necessario
  (l’immagine), tranne il nucleo del sistema operativo e l'hardware. Una copia
  in funzione della scatola (il container) è usa e getta, e ciò che deve
  sopravvivere si tiene fuori.
- Per andare più veloci si servono più richieste in una volta sola, si scrivono
  i numeri con meno cifre e, al limite, li si arrotonda ai 256 gradini di una
  scala (la quantizzazione, come una GIF che usa 256 colori invece di milioni
  senza togliere un pixel). Il modello diventa quattro volte più leggero e
  appena meno preciso, e la perdita va misurata ogni volta.
- Servire a gruppi rende più lenta ogni singola risposta, ma finché il servizio
  non sta al passo con le richieste, passati i primi arrivati, fa aspettare
  tutti di meno, come il forno che con l'infornata grande smaltisce la fila.
- Non si promette il tempo medio di risposta, che quasi nessuno vive davvero,
  ma il caso quasi peggiore: «il 95% entro dieci minuti». Quel tempo, dieci
  minuti, si chiama percentile (qui il novantacinquesimo), e il cliente
  scontento è quello del piccolo gruppo lento, non il cliente medio.
- Una versione nuova si attiva per gradi, non per tutti in una volta: prima
  funziona in ombra, senza che le sue risposte arrivino a nessuno; poi la si fa
  provare a pochi utenti. Per sapere se è migliore si dividono gli utenti in
  gruppi estratti a sorte, si assegna a ciascun gruppo una versione diversa e si
  osserva quale funziona meglio.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Per un modello in produzione si sceglie anzitutto il regime di inferenza:
  *batch* (in blocco, offline, per massimizzare il throughput), *online*
  (sincrono, con un budget di latenza stretto) o *streaming* (flusso continuo
  di eventi) {cite}`huyen2022designing`.
- Nel serving online il modello sta dietro un endpoint, gestito da un model
  server che carica i pesi una volta sola. L'immagine Docker congela l'ambiente
  e lo rende riproducibile {cite}`kreuzberger2023machine` sugli host con la
  stessa architettura di CPU, mentre il kernel e il driver della GPU restano
  quelli dell'host.
- Lo scheletro corretto di un servizio d'inferenza in PyTorch comprende
  `load_state_dict` all'avvio, `model.eval()` (per il *dropout* e per la
  *BatchNorm*, che in modalità di addestramento aggiornerebbe le sue medie con i
  dati di produzione) e `torch.no_grad()`, per non costruire il grafo del
  backward.
- Le leve per accelerare sono il batching dinamico, la riduzione della
  precisione (`float16`, come nel capitolo PyTorch) e la quantizzazione a `int8`
  con la mappa affine $\hat{w} = s\,(q - z)$, definita da una scala e da un
  livello dello zero {cite}`jacob2018quantization` (in `quantize_dynamic`, $z =
  0$ sui pesi e $z$ ricalcolato a ogni batch sulle attivazioni). La
  quantizzazione riduce la memoria di circa 4× sui pesi che si quantizzano (con
  i soli `nn.Linear`, su una rete mista il guadagno complessivo è molto minore),
  con un piccolo calo di accuratezza, da misurare sempre. La scala per canale
  costa uno scalare per canale d'uscita, trascurabile rispetto ai pesi dello
  strato, ed evita che un solo canale anomalo allarghi il gradino di tutti gli
  altri.
- L'esportazione separa il modello dal codice che l'ha addestrato:
  `torch.export` cattura il grafo, e da PyTorch 2.9 l'esportatore ONNX si
  appoggia a esso invece di esserne l'alternativa (serve `onnxscript`, che non è
  una dipendenza di `torch`).
- I termini sono tre: l’SLI è ciò che si misura (la p99 della latenza), lo SLO è
  la soglia che il team si impone su quell'indicatore, lo SLA è il contratto con
  le penali. Uno SLO serio si scrive sui percentili alti (p95, p99), non sulla
  media, e va bilanciato con il throughput e con il costo per richiesta.
- Il compromesso fra latenza e throughput vale oltre il punto in cui la capacità
  copre il carico: prima di quel punto la coda è instabile, e batch più grandi
  migliorano entrambe le grandezze insieme.
- Le nuove versioni si rilasciano per gradi di esposizione (*shadow*, che non
  serve nessuno; *canary*, che serve pochi utenti), per non danneggiare il
  servizio in produzione. Il test A/B, che confronta due versioni su gruppi di
  utenti assegnati a caso, risponde a un'altra domanda: quale delle due sia
  migliore.
```
`````
