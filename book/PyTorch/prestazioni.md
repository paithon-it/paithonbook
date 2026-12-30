---
titolo_ricerca: "Prestazioni in PyTorch: GPU, precisione mista e scala"
descrizione: "Come far girare PyTorch più veloce: perché la GPU, precisione
  mista, misure corrette con la coda asincrona, torch.compile e parallelismo
  dati su più GPU."
---
# Prestazioni e scala: spremere l'hardware

Nell'autunno del 2012 la gara mondiale di riconoscimento di immagini,
ImageNet, fu vinta da una rete neurale, **AlexNet**, con un distacco che non si
era mai visto. La rete aveva 60 milioni di parametri, addestrati su 1,2 milioni
di fotografie {cite}`krizhevsky2012imagenet`. A distanza di anni colpisce
soprattutto l'hardware su cui fu addestrata: non un supercomputer, ma due
schede grafiche da videogiocatori (GeForce GTX 580, circa 500 dollari l'una),
montate in un normale PC, che lavorarono sul dataset per cinque-sei giorni.

Già nell'introduzione del loro lavoro gli autori scrissero, con disarmante
franchezza, che i risultati sarebbero migliorati "semplicemente aspettando GPU
più veloci e dataset più grandi". Avevano ragione, e da allora il deep
learning e l'hardware sono cresciuti insieme: reti più grandi giustificano chip
più potenti, e chip più potenti rendono possibili reti ancora più grandi.

Finora hai visto *che cosa* si costruisce in PyTorch: tensori, moduli, il ciclo
di addestramento. Ora la domanda è *quanto in fretta* lo si può far girare.
Vediamo perché la GPU è lo strumento adatto, come si può quasi raddoppiare la
velocità dimezzando i byte di ogni numero e come si misura correttamente un
tempo su una GPU. Vediamo anche che cosa fa `torch.compile`, come si addestra
una rete su più schede, da quali valori conviene far partire i pesi e che cosa
conta quando la scheda è una sola, o non c'è affatto. Il capitolo {doc}`«GPU e
calcolo parallelo» </GPU/overview>` descrive poi l'hardware dall'interno.

## Perché la GPU: moltiplicazioni indipendenti

Nella {doc}`sezione sui tensori <tensori>` hai usato il comando `.to(device)`
per spostare il modello e i dati sulla scheda grafica; qui vediamo perché
conviene farlo. Dal punto di vista dell'hardware, i calcoli di una rete neurale
sono quasi soltanto moltiplicazioni fra tabelle di numeri (le matrici
dell'algebra lineare), cioè milioni di prodotti e di somme tutti uguali fra
loro. Soprattutto, sono in gran parte indipendenti: [ogni numero del risultato
si calcola senza aspettare gli altri]{.pt-matita}.

`````{tab} Elementare
Per un lavoro così ci sono due squadre a disposizione. La prima è la CPU: otto
operai molto qualificati, capaci di svolgere qualunque compito complicato
(prendere decisioni, gestire eccezioni, cambiare lavoro di continuo). La
seconda è la GPU: decine di migliaia di manovali che sanno eseguire soltanto
operazioni elementari, ma tutti insieme, nello stesso istante. Se il lavoro
consiste nel ripetere milioni di volte "prendi questi due numeri, moltiplicali,
somma il risultato", la squadra dei manovali vince con largo margine, perché
servono molte braccia e non operai esperti. Il lavoro di una rete neurale è di
questo tipo.

Prendi, ad esempio, uno strato che collega 1000 neuroni ad altri 1000. Ciascuno
dei mille neuroni di destra raccoglie un contributo da ciascuno dei mille di
sinistra, quindi per una sola immagine servono un milione di moltiplicazioni.
Su un vassoio di 64 esempi le moltiplicazioni diventano 64 milioni, per un
*singolo strato* e a ogni passo dell'addestramento. Una CPU esegue questi
calcoli in fila, uno dopo l'altro; una scheda grafica ne esegue migliaia nello
stesso istante, perché è nata per fare lo stesso lavoro sui pixel dei
videogiochi.

Il modo più facile per sprecare i manovali è lasciarli senza materiale: mille
braccia ferme ad aspettare il camion valgono quanto un operaio solo. Conta
anche il modo in cui il materiale arriva, perché un camion che fa mille viaggi
con un mattone alla volta impiega molto più tempo di uno che porta i mattoni a
bancali interi. Qui il materiale sono i numeri, il magazzino è la memoria e il
cantiere sono le unità di calcolo. La strada che porta il materiale dal
magazzino al cantiere è stretta rispetto alle dimensioni del cantiere, e così
per buona parte della giornata il numero di muri costruiti dipende dalla
quantità di materiale che arriva, non dal numero di braccia pronte a usarlo.
`````

`````{tab} Superiore
Il prodotto tra una matrice $(M, K)$ e una $(K, N)$ richiede circa $2MNK$
operazioni in virgola mobile, e le $MN$ componenti del risultato sono
indipendenti fra loro (ciascuna è una somma di $K$ prodotti). Il prodotto fra
matrici offre quindi un parallelismo di dati quasi perfetto. Le GPU adottano
un'architettura *throughput oriented*, che punta a massimizzare il lavoro
svolto nell'unità di tempo, con migliaia di unità di calcolo semplici. Il loro
modello di esecuzione è SIMT (*single instruction, multiple threads*): i
thread di un gruppo eseguono la stessa istruzione, ciascuno sui propri dati e
con i propri registri. Le CPU sono invece *latency oriented*: hanno pochi core
complessi, ottimizzati per eseguire nel minor tempo possibile un singolo
flusso di istruzioni. Alle unità semplici molte GPU NVIDIA affiancano i tensor
core, dedicati al prodotto tra piccole matrici.

Più spesso del calcolo, il collo di bottiglia è il movimento dei dati: la banda
della memoria interna della GPU e, in misura ancora maggiore, il bus PCIe fra
CPU e GPU. Tenere la GPU *rifornita* di dati conta quindi quanto la potenza
della GPU stessa. Ogni trasferimento comporta anche una latenza fissa, che
si aggiunge al tempo necessario per spostare i byte, e per questo i dati si
trasferiscono a batch interi invece che un esempio alla volta.

Per stabilire se a limitare un'operazione sia il calcolo o la memoria si usa
l’**intensità aritmetica** (*arithmetic intensity*), cioè il rapporto fra il
numero di operazioni eseguite e il numero di byte spostati. Ad esempio, un
prodotto fra matrici $n \times n$ in `float32` esegue $2n^3$ operazioni su
$3n^2$ numeri da 4 byte (due matrici lette e una scritta, una volta sola
ciascuna): l'intensità vale quindi $n/6$ operazioni per byte, e cresce con
$n$. Una somma elemento per elemento esegue $n^2$ operazioni sugli
stessi $3n^2$ numeri, cioè $1/12$ di operazione per byte, qualunque sia $n$.
In generale ogni scheda ha una soglia, pari al rapporto fra la sua potenza di
calcolo e la sua banda di memoria: un'operazione con intensità inferiore alla
soglia è limitata dalla memoria, una con intensità superiore è limitata dal
calcolo.
`````

## Metà dei byte, quasi doppia velocità: la precisione mista

Ogni numero di un tensore `float32` occupa 4 byte, cioè 32 bit (un byte è
formato da otto bit, e il nome `float32` viene da qui). Ci si può chiedere se
servano davvero tutti. La **precisione mista** (*mixed precision*)
{cite}`micikevicius2018mixed` parte da questa domanda: usa numeri da 16 bit,
lunghi la metà, nei punti in cui la precisione piena non serve, e conserva il
`float32` dove invece è indispensabile.

Non è ovvio che numeri più corti rendano il calcolo più veloce, e le ragioni
per cui lo fanno sono due. La prima riguarda le operazioni limitate dalla
memoria, che in una rete sono molte (le attivazioni, le normalizzazioni, le
somme dei residui). In queste operazioni la maggior parte del tempo serve a
spostare i numeri fra la memoria e le unità di calcolo, che nel frattempo
restano quasi sempre in attesa. [Dimezzando la lunghezza dei numeri si dimezza
il traffico, e il tempo scende quasi in proporzione]{.pt-matita}.

La seconda ragione vale per i prodotti fra matrici grandi, che sono limitati
dal calcolo, e dipende dai **tensor core**: circuiti progettati apposta per
moltiplicare piccole matrici, che stanno accanto alle unità di calcolo
ordinarie e di norma entrano in funzione quando i numeri sono corti. Le schede
NVIDIA per datacenter ne sono dotate dal 2017, quelle da videogiocatori dalla
serie GeForce RTX, del 2018.

`````{tab} Elementare
Per pesare le patate non serve il bilancino del farmacista: basta la bilancia
da cucina, meno precisa ma più rapida. Allo stesso modo, un numero in
precisione piena porta con sé circa 7 cifre significative, uno in mezza
precisione circa 3, e per la maggior parte dei calcoli di una rete
(attivazioni, moltiplicazioni) tre cifre bastano. Scrivere numeri lunghi la
metà vuol dire spostare metà dei byte, e nelle operazioni in cui il tempo serve
soprattutto a spostarli la velocità quasi raddoppia, con pochi svantaggi.
Sulle schede dotate di circuiti appositi per i numeri corti diventano più
rapidi anche i calcoli.

I numeri corti hanno però un punto debole: i numeri piccolissimi. Certi
gradienti sono così piccoli che, arrotondati a 16 bit, diventano esattamente
zero, e un gradiente nullo è una lezione persa, perché il peso corrispondente
smette di imparare. Il rimedio funziona come una lente d'ingrandimento. Prima
di calcolare i gradienti si moltiplica la loss per un fattore grande, in modo
che anche i gradienti più piccoli restino visibili; poi, subito prima di
aggiornare i pesi, si dividono i gradienti per lo stesso fattore, e tutto
torna alla scala giusta.

In PyTorch la lente si chiama `GradScaler`, e il fattore non devi sceglierlo
tu: lo sceglie lo scaler. Finché tutto procede regolarmente lo raddoppia;
quando ha ingrandito troppo, cioè quando qualche numero esce dai margini del
foglio, scarta le correzioni di quel passo e riparte con metà
dell'ingrandimento. I valori che sceglie sono sempre potenze di due
($65\,536$, cioè $2^{16}$, è il più comune), e la ragione sta nel modo in cui
i numeri sono scritti. Un numero in virgola mobile è scritto in binario, e
moltiplicarlo per una potenza di due equivale a moltiplicare per mille un
numero scritto in decimale: sposta la virgola e lascia le cifre come sono. La
lente, quindi, ingrandisce senza alterare nessuna cifra.

Non tutti i numeri, però, sono corti. Chi pesa annota man mano i risultati su
un quaderno, e sul quaderno tiene il totale con tutte le cifre. Se sul
quaderno c'è $0{,}512$ e la correzione di un passo vale $0{,}0002$, con tre
sole cifre la correzione non entra nel totale, che resta $0{,}512$; con tutte
le cifre, invece, la correzione entra e si somma alle altre.

Diecimila correzioni di quella grandezza spostano il totale di due unità
intere, oppure non lo spostano affatto: dipende soltanto da quante cifre tiene
il quaderno. Per questo le pesate si fanno con la bilancia rapida e il totale
si tiene con tutte le cifre, e nella rete i pesi restano lunghi anche mentre i
calcoli intermedi si fanno con numeri corti.
`````

`````{tab} Superiore
Il formato `float32` ha 1 bit di segno, 8 di esponente e 23 di mantissa; il
`float16` ne ha rispettivamente 1, 5 e 10. Ha quindi non solo una precisione
minore, ma anche un intervallo dinamico molto più stretto, per cui i gradienti
più piccoli del minimo denormale, $2^{-24} \approx 6 \cdot 10^{-8}$, vanno in
*underflow*, cioè vengono arrotondati a zero.

Il **loss scaling** proposto in {cite}`micikevicius2018mixed` moltiplica
$\mathcal{L}$ per un fattore $s$ prima del backward e divide i gradienti per
$s$ prima dello `step`. La correzione è esatta, dato che i gradienti scalano
linearmente: $\nabla(s\mathcal{L}) = s\nabla\mathcal{L}$. `GradScaler` adatta
$s$ dinamicamente: parte da $s = 2^{16}$, lo raddoppia dopo $2000$ passi
consecutivi senza traboccamenti e, appena un gradiente risulta `inf` o `NaN`,
lo dimezza e salta l'aggiornamento. Si noti che il massimo valore finito del
`float16` è $65\,504$, quindi un $s$ troppo grande produce un traboccamento
verso l'alto (*overflow*) invece che verso il basso.

I pesi del modello restano in `float32`, perché aggiornamenti piccoli applicati
a pesi a 16 bit andrebbero persi nell'arrotondamento, e `autocast` li converte
al volo soltanto dentro le singole operazioni. È l'idea della copia *master*
dei pesi proposta nello stesso lavoro. L'alternativa moderna è il bfloat16 (1,
8, 7), che ha lo stesso esponente del `float32` e quindi lo stesso intervallo
dinamico: non richiede lo scaler, ma ha una mantissa più corta. È il formato
preferito sulle GPU NVIDIA da Ampere in poi e sulle TPU, dove è nato.

Un terzo formato, infine, entra in uso anche senza essere richiesto
esplicitamente. Sulle GPU da Ampere in poi le convoluzioni di cuDNN usano per
default il TF32 (8 bit di esponente, 10 di mantissa) dentro i tensor core,
mentre i prodotti fra matrici restano in `float32` pieno finché non si chiama
`torch.set_float32_matmul_precision("high")`.
`````

Nel {doc}`ciclo di addestramento <addestramento>` la precisione mista si
introduce con cinque righe. La prima, all'inizio del programma, crea il
`GradScaler`, l'oggetto che moltiplica la loss prima del `backward()`. La
seconda è `autocast`, il gestore di contesto che si scrive attorno alle due
righe della previsione e della loss: al suo interno sceglie, operazione per
operazione, quali eseguire in sedici bit e quali in `float32`. Le ultime tre
righe prendono il posto delle solite chiamate a `backward()` e `step()`. Sono
`scaler.scale(loss).backward()`; `scaler.step(optimizer)`, che riporta i
gradienti in scala prima di aggiornare i pesi; e `scaler.update()`, che
ricalibra il fattore.

I formati corti che `autocast` può usare sono due, `float16` e `bfloat16`, e
il codice sceglie il secondo quando gira senza scheda grafica. Per il momento
basta sapere che sono due modi diversi di scrivere un numero in sedici bit; la
differenza fra i due si capirà dopo aver eseguito il programma.

```python
import torch
from torch import nn

torch.manual_seed(0)                             # stessi numeri a ogni lancio

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
# su GPU si usa float16, che ha bisogno del GradScaler; su CPU l'autocast
# lavora in bfloat16, che ne fa a meno
mezza = torch.float16 if dispositivo == "cuda" else torch.bfloat16

model = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 128), nn.ReLU(),
                      nn.Linear(128, 10)).to(dispositivo)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
train_loader = [(torch.randn(16, 1, 28, 28), torch.randint(0, 10, (16,)))
                for _ in range(3)]               # tre batch finti, per far girare il ciclo

scaler = torch.amp.GradScaler(dispositivo)       # fattore di scala della loss

for i, (X, y) in enumerate(train_loader):
    X, y = X.to(dispositivo), y.to(dispositivo)
    optimizer.zero_grad()
    with torch.autocast(dispositivo, dtype=mezza):
        y_pred = model(X)                        # forward in mezza precisione
        loss = criterion(y_pred, y)
    scaler.scale(loss).backward()                # loss amplificata, poi backward
    scaler.step(optimizer)                       # gradienti riportati in scala
    scaler.update()                              # ricalibra il fattore di scala
    print(f"batch {i}: loss {loss.item():.4f} | uscita {y_pred.dtype}"
          f" | loss {loss.dtype}")
```

```text
batch 0: loss 2.2802 | uscita torch.bfloat16 | loss torch.float32
batch 1: loss 2.3753 | uscita torch.bfloat16 | loss torch.float32
batch 2: loss 2.3972 | uscita torch.bfloat16 | loss torch.float32
```

Su una scheda grafica l'uscita del modello risulterebbe `torch.float16` invece
di `torch.bfloat16`. `autocast` usa i sedici bit per i prodotti fra matrici
(`linear`, le convoluzioni, `matmul`), cioè per il grosso del lavoro, e li
evita nelle operazioni numericamente delicate, il cui elenco varia a seconda del
dispositivo. Su GPU, in `float16`, la documentazione di PyTorch elenca fra le
operazioni tenute in `float32` le somme lunghe come `sum` e `norm`, `softmax`
e `log_softmax`, `exp` e `log`, le normalizzazioni e le loss. Su CPU, in
`bfloat16`, che ha lo stesso intervallo del `float32`, somme, `softmax`,
`exp`, `log` e normalizzazioni escono dall'elenco: restano le loss e
operazioni meno frequenti in una rete, come quelle di algebra lineare.

Ogni riga stampata lo conferma: l'uscita del modello è in mezza precisione e
la loss in `float32`, mentre i pesi, sul disco e in memoria, sono rimasti tutti
a 32 bit. Le conversioni avvengono infatti al volo, dentro le singole
operazioni, e il modello non viene modificato.

I due formati corti differiscono nel modo in cui ripartiscono i loro sedici
bit. Dentro un computer un numero si scrive in due parti: una dice quanto è
grande, cioè il suo ordine di grandezza (miliardi, oppure miliardesimi),
l'altra dice con quante cifre lo si conosce. Il `float16` dedica più bit alle
cifre e meno all'ordine di grandezza; il **bfloat16** fa
il contrario, e raggiunge gli stessi estremi del `float32`: verso il basso
arriva a numeri con trentasette zeri dopo la virgola, e verso l'alto a numeri
altrettanto grandi.

Ne segue che con il bfloat16 il problema dei gradienti minuscoli, quello per
cui serviva il `GradScaler`, non si pone: di fatto nessun gradiente viene
arrotondato a zero perché troppo piccolo per essere rappresentato. Si perdono
cifre decimali, che qui non servono, e in compenso il programma si semplifica,
perché lo scaler si può togliere del tutto. Sulle GPU recenti il bfloat16 si
sceglie scrivendo `dtype=torch.bfloat16`.

Nel programma della precisione mista lo scaler c'è comunque, perché il codice
deve girare in tutti e due i casi. Con il bfloat16 lo scaler non si disattiva
da solo: resta attivo e moltiplica la loss per un fattore che parte da
$65\,536$ e raddoppia a ogni serie di $2000$ passi senza traboccamenti. Questo
non ha alcun effetto sul risultato, perché moltiplicare e poi dividere per una
potenza di due restituisce i numeri esattamente com'erano.

## Misurare davvero: la coda asincrona

Prima di ottimizzare un programma bisogna saperne misurare i tempi, e su una
GPU la misura nasconde una trappola in cui cade quasi chiunque la prima volta.

`````{tab} Elementare

[Quando scrivi un'operazione su GPU, Python non aspetta che venga
eseguita]{.pt-matita}: la mette in coda e passa subito alla riga successiva.
È il motivo per cui la GPU riesce a restare occupata: mentre lavora su
un'operazione, il programma le sta già preparando quelle dopo.

Di conseguenza un cronometro messo attorno a un pezzo di codice misura il
tempo necessario ad accodare le operazioni, non quello necessario a eseguirle.
Da qui nascono i confronti assurdi, come «PyTorch è mille volte più veloce di
NumPy»: in realtà, quando il cronometro si ferma, PyTorch non ha ancora fatto
niente.

Per misurare il tempo vero bisogna dire esplicitamente al programma «fermati
qui finché la GPU non ha finito», e bisogna dirlo due volte: prima di far
partire il cronometro, perché nella coda può esserci ancora del lavoro
precedente, e alla fine, prima di leggere il tempo. Lo stesso fenomeno inganna
anche nel verso opposto: se una riga sembra lentissima, spesso è soltanto la
prima ad aver chiesto un risultato, e ha dovuto aspettare che la GPU
smaltisse tutta la coda accumulata.

La coda, però, offre anche un vantaggio: il vassoio di esempi successivo può
mettersi in viaggio verso la scheda mentre questa lavora ancora su quello
attuale, e così il viaggio non aggiunge tempo.

Questo non succede da sé. Quando manda un vassoio alla scheda, di norma il
programma si ferma finché non è arrivato, e per farlo proseguire bisogna
chiederlo. Perché poi il vassoio viaggi davvero mentre la scheda lavora servono
altri due accorgimenti, che si dimenticano quasi sempre.

Il vassoio deve stare in un punto fisso, e non su uno scaffale che ogni tanto
viene riordinato: lì chi va a prenderlo non può contare di trovarlo dov'era,
deve prima cercarlo, e il viaggio comincia quando la scheda è già ferma ad
aspettare. Inoltre il viaggio deve avere una coda sua, separata da quella del
lavoro: nella stessa coda il vassoio parte solo quando la scheda ha finito tutto
ciò che viene prima. Se manca uno dei due, il viaggio non può svolgersi mentre
la scheda lavora, e al massimo si risparmia l'attesa del programma.

Con due code, infine, l'ordine non è più garantito: prima di cominciare il
vassoio nuovo la scheda deve controllare che sia arrivato, altrimenti lavora su
un vassoio ancora mezzo vuoto.

`````

`````{tab} Superiore

[Le chiamate CUDA sono asincrone rispetto all'host, cioè vengono inserite in
uno *stream* e ritornano immediatamente]{.pt-matita}. La sincronizzazione
avviene solo in punti precisi, che conviene conoscere perché sono anche i
punti in cui il codice rallenta senza un motivo apparente: un `.item()`, un
`.cpu()`, un `.to(device)` dalla CPU senza `non_blocking=True`, una `print` del
tensore, un `if` che dipende da un valore calcolato sulla GPU. Ciascuno di
questi costrutti è una barriera implicita, e per questo registrare nel log la
loss a ogni passo può rallentare sensibilmente l'addestramento.

Per cronometrare correttamente si chiama `torch.cuda.synchronize()` prima di
far partire il cronometro, in modo da svuotare la coda pregressa, e di nuovo
dopo il blocco da misurare.

In alternativa si registrano nello stream due `torch.cuda.Event`, uno prima e
uno dopo il blocco, creati con `enable_timing=True`, perché di default un
evento non misura il tempo. La registrazione non blocca l'host, ma prima di
leggere il tempo bisogna aspettare che la GPU abbia completato entrambi gli
eventi, ad esempio con un solo `torch.cuda.synchronize()` alla fine. A quel
punto `inizio.elapsed_time(fine)` restituisce i millisecondi trascorsi fra
l'uno e l'altro, misurati sul lato GPU.

L'asincronia riguarda anche i trasferimenti dalla CPU alla GPU, ma va chiesta:
`tensore.to(device)` aspetta la fine della copia, mentre con `non_blocking=True`
PyTorch non la aspetta, e l'host può accodare subito il lavoro successivo.
Perché l'host sia davvero libero, però, la memoria di origine deve essere
*pinned*, cioè bloccata in pagine che il sistema operativo non può spostare su
disco (non swappabili): è ciò che ottiene `pin_memory=True` nel `DataLoader`. Se
non lo è, il driver può far aspettare l'host lo stesso.

Perché la copia si svolga mentre la GPU calcola, la memoria pinned non basta:
la copia deve stare in uno stream diverso da quello dei kernel, poiché le
operazioni di uno stesso stream si eseguono una dopo l'altra, e la scheda deve
avere libero un motore DMA (*direct memory access*), cioè una delle unità che
eseguono le copie senza occupare quelle di calcolo.

Fra due stream, inoltre, l'ordine non è garantito: prima che i kernel leggano il
batch, il loro stream deve aspettare quello della copia con `wait_stream`, e
`record_stream` impedisce che la memoria del batch venga riassegnata mentre è
ancora in uso. Altrimenti il modello può calcolare su dati incompleti, senza che
compaia nessun errore.

Con la memoria pinned e un solo stream, che è il caso del ciclo di addestramento
consueto, `non_blocking=True` evita quindi che l'host aspetti, ma non sovrappone
la copia al calcolo della GPU. È una micro-ottimizzazione utile, che spesso però
si copia aspettandosi anche il secondo effetto.

`````

Ecco un programma che misura la stessa operazione in due modi, una volta
aspettando che la scheda abbia finito e una volta senza aspettare, e stampa i
due tempi per confrontarli.

```python
import time
import torch

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
A = torch.randn(1024, 1024, device=dispositivo)

def cronometra(sincronizza):
    """Il parametro decide se aspettare la GPU alla fine: True sì, False no."""
    if dispositivo == "cuda":
        torch.cuda.synchronize()          # parti da una coda vuota
    t0 = time.perf_counter()
    for _ in range(10):
        B = A @ A
    if sincronizza and dispositivo == "cuda":
        torch.cuda.synchronize()          # aspetta che la GPU abbia finito DAVVERO
    return time.perf_counter() - t0

for _ in range(3):                        # riscaldamento, fuori dal cronometro
    A @ A

print(f"dispositivo: {dispositivo}")
senza = min(cronometra(False) for _ in range(3))   # il minimo, non la prima misura
con   = min(cronometra(True)  for _ in range(3))
print(f"senza synchronize: {senza * 1000:8.2f} ms")
print(f"con synchronize  : {con   * 1000:8.2f} ms")
if dispositivo == "cpu":
    print(f"(su CPU non c'è coda asincrona: i due numeri sono dello stesso "
          f"ordine, qui a {abs(con - senza) / senza:.0%} di distanza)")
```

Il codice contiene due precauzioni che valgono per qualunque misura di tempo,
non solo per questa. La prima è il riscaldamento: le prime chiamate richiedono
lavori che le successive non ripetono (l'avvio dei thread di calcolo, la
memoria da preparare al primo uso), quindi si eseguono a vuoto e non si
misurano. La
seconda consiste nel prendere il minimo di più ripetizioni invece della prima
misura, perché il minimo corrisponde alla ripetizione in cui il computer è
stato meno disturbato da altri processi, e su una macchina condivisa è la
statistica meno rumorosa.

Su CPU, con queste due precauzioni, i due tempi coincidono a meno del rumore
di misura, che su una macchina condivisa può non essere piccolo e può spostare
il confronto in un senso o nell'altro. Il motivo è che sulla CPU la coda non
esiste, e ogni operazione viene eseguita subito. Su una GPU, invece, la riga
«senza synchronize» stampa un tempo assurdamente piccolo e quella «con
synchronize» il tempo vero. L'esecuzione su CPU fa quindi da prova in bianco:
è fatta apposta dove il fenomeno non deve comparire, e serve ad accertare che
la differenza misurata sulla GPU dipenda dal fenomeno in esame e non dallo
strumento.

Conviene ripetere questo esperimento su una scheda vera appena se ne ha una a
disposizione. Chi non ce l'ha può usare gratuitamente Google Colab, un
servizio che esegue i notebook dal browser su macchine remote; basta
ricordarsi di chiedere una GPU nelle impostazioni prima di cominciare.

Il cronometro dice quanto tempo è trascorso, ma non in quali operazioni è
stato speso. Per saperlo serve un **profilatore** (*profiler*), uno strumento
che registra ogni operazione eseguita insieme alla sua durata. Con
`torch.profiler` si registra un'epoca di addestramento del modello della
precisione mista, con i suoi tre batch finti. La tabella stampata mette in
testa le operazioni che hanno richiesto più tempo, e i tempi cambiano da una
macchina all'altra.

```python
from torch.profiler import profile, ProfilerActivity

attivita = [ProfilerActivity.CPU]
if dispositivo == "cuda":
    attivita.append(ProfilerActivity.CUDA)
with profile(activities=attivita) as prof:
    for X, y in train_loader:
        X, y = X.to(dispositivo), y.to(dispositivo)
        optimizer.zero_grad()
        criterion(model(X), y).backward()
        optimizer.step()
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=5))
```

Se in testa alla tabella ci sono copie e attese sui dati invece dei prodotti
fra matrici, il collo di bottiglia è la catena dei dati. Se ci sono
moltissime operazioni minuscole, ciascuna con il suo viaggio in memoria,
conviene fonderle fra loro, ed è il compito della compilazione.

## Una riga per compilare: `torch.compile`

Il grafo che si costruisce mentre il codice viene eseguito (in inglese si dice
*define-by-run*), descritto {doc}`nell'apertura del capitolo <overview>`, ha
un inconveniente: il modello viene eseguito un'operazione alla volta, e ogni
operazione deve leggere i suoi dati dalla memoria della GPU e riscriverci il
risultato. Da PyTorch 2.0 (2023) il rimedio sta in una riga:

```python
model = torch.compile(model)   # tutto qui: il resto del codice non cambia
```

`````{tab} Elementare
Un cuoco può seguire la ricetta una riga alla volta: apre il frigo, prende il
burro, chiude il frigo; apre il frigo, prende le uova, e così via. Un altro
cuoco legge la ricetta tutta in anticipo e si organizza, così va al frigo una
volta sola e prende tutto l'occorrente. `torch.compile` fa come il secondo:
legge il tuo modello tutto insieme, si accorge che tre operazioni consecutive
possono diventare una sola e riscrive i passaggi in una versione ottimizzata.

La prima esecuzione è *più lenta*, perché studiare la ricetta richiede tempo;
le successive sono più veloci. [Conviene quindi quando lo stesso piatto va
cucinato migliaia di volte]{.pt-matita}, come in un addestramento lungo su un
modello grande, e non conviene per un assaggio: in un esperimento di due
minuti il tempo di compilazione annulla tutto il guadagno.

L'organizzazione del cuoco vale finché il servizio resta lo stesso. Se cambia
il numero di coperti, cioè la forma dei dati che arrivano (un vassoio di
esempi più grande, frasi più lunghe), il piano studiato non va più bene: il
cuoco deve rileggere la ricetta da capo, e lo studio richiede di nuovo tempo.

Per accorgersi in tempo di un cambiamento, prima di ogni piatto il cuoco
controlla che i coperti siano ancora quelli, e anche questo controllo richiede
tempo. Su un piatto di due soli ingredienti il controllo dura più di quanto la
riorganizzazione faccia risparmiare. In quel caso la cucina organizzata resta
più lenta di quella disordinata anche dopo il primo piatto, e il tempo dedicato
a studiare la ricetta non si recupera mai.

Infine, se nella ricetta c'è un passaggio che si decide solo assaggiando
(quanto sale aggiungere, a seconda di come è venuto il piatto), il cuoco non
può organizzare tutto in anticipo: studia la ricetta a pezzi, prima e dopo
l'assaggio, e il guadagno si riduce.
`````

`````{tab} Superiore
Dietro questa riga lavorano due componenti: **TorchDynamo** intercetta il
bytecode Python e ne estrae un grafo di operazioni, mentre **TorchInductor**
genera kernel fusi (su GPU, in Triton). Il guadagno principale viene dalla
**kernel fusion**: tre operazioni elemento per elemento eseguite in sequenza
diventano un kernel unico, che legge e scrive la memoria una volta invece di
tre. Il vantaggio è decisivo, perché molte reti sono *memory bound*, cioè
limitate dalla banda di memoria più che dal calcolo.

Il grafo è protetto da *guard*, controlli che ne verificano le condizioni di
validità: se cambiano le forme dei tensori, o i valori Python da cui dipende
un ramo del codice, il grafo si ricompila, con un ulteriore overhead. Sulle
forme, però, PyTorch evita le ricompilazioni continue: alla prima
ricompilazione dovuta a una dimensione cambiata tratta quella dimensione come
un simbolo, e con `dynamic=True` lo fa fin dall'inizio. Dove il codice Python
non si lascia tracciare (un `if` su un valore del tensore, un `print`, una
chiamata a una libreria esterna) il grafo si spezza in più parti, ciascuna
compilata separatamente, e i punti di rottura si chiamano *graph break*:
`torch._dynamo.explain` li elenca, e `fullgraph=True` trasforma uno
spezzamento in un errore.

Anche la modalità di compilazione influisce sul risultato. `mode="default"`
bilancia guadagno e tempo di compilazione; `"reduce-overhead"` usa i CUDA
graph per ridurre il tempo di lancio dei kernel; `"max-autotune"` prova più
implementazioni dei prodotti fra matrici e compila più a lungo.

Nei benchmark con cui PyTorch 2.0 è stato presentato (163 modelli open source
su una GPU A100) il guadagno medio in addestramento era del 43%. Il valore è
una media pesata (0,75 per la precisione mista, 0,25 per `float32`) fra il 51%
ottenuto con la precisione mista e il 21% ottenuto in `float32`. La varianza,
però, è alta: i modelli grandi e statici guadagnano di più, quelli piccoli o
con forme variabili guadagnano poco o nulla, e a volte diventano più lenti.

Su una MLP per MNIST in CPU, ad esempio, la sola prima compilazione richiede
alcuni secondi a freddo, a fronte di un addestramento che dura minuti. Anche a
regime il modello compilato può restare più lento dell'esecuzione *eager*,
soprattutto con la macchina sotto carico. Su CPU TorchInductor è meno
ottimizzato, e ciò che si osserva qui non vale per una GPU, dove va misurato
di nuovo. In pratica, [conviene attivarlo quando l'addestramento dura ore,
misurare, e tenerlo solo se il cronometro conferma il guadagno]{.pt-matita}.
`````

## Più GPU, un solo modello: il parallelismo dati

Quando una GPU non basta, la strategia più comune è il **parallelismo dati**
(*data parallelism*), che divide i *dati* e lascia intero il *modello*. Ogni
GPU riceve una copia identica della rete e una fetta del mini-batch, e calcola
i gradienti sulla propria fetta. Poi le copie si riallineano con
un'operazione collettiva, l’**all-reduce**: ogni copia contribuisce con il
proprio vettore dei gradienti, e tutte ricevono la somma dei vettori di tutte,
che qui viene divisa per il numero di copie per ottenerne la media
({numref}`fig-parallelismo-dati`). La {doc}`sezione sul parallelismo
distribuito </GPU/parallelismo-distribuito>` descrive il costo
dell'all-reduce e spiega perché cresca pochissimo con il numero di schede.

```{figure} ../figures/parallelismo-dati.svg
:name: fig-parallelismo-dati
:alt: Un mini-batch si divide in tre parti che vanno a tre GPU, ognuna con una replica identica del modello; i tre gradienti locali confluiscono in un nodo di all-reduce che ne calcola la media e la restituisce a tutte le GPU, che applicano lo stesso aggiornamento dei pesi.
:width: 90%

Parallelismo dati: ogni GPU calcola i gradienti sulla propria fetta di batch;
l'all-reduce ne fa la media e la restituisce a tutte, che restano così copie
identiche.
```

`````{tab} Elementare
Ci sono trecento verifiche da correggere, tre insegnanti e una sola griglia di
valutazione, che si migliora strada facendo, come se imparasse dai compiti che
vede. Ogni insegnante prende cento compiti e una *fotocopia* della griglia, e
mentre corregge annota le modifiche che farebbe: "questa domanda va pesata di
più", "qui l'errore è meno grave". Finita la pila, i tre si riuniscono, fanno
la media delle proposte e la applicano tutti e tre, identica, alla propria
fotocopia. In questo modo hanno corretto in un terzo del tempo, e le tre
griglie sono ancora perfettamente uguali, come se avesse corretto tutto una
persona sola.

[Le pile però devono essere uguali, e per questo si contano prima di
cominciare]{.pt-matita}. Se un insegnante ne corregge centocinquanta e un
altro cinquanta, la media delle tre proposte dà ai cinquanta compiti lo stesso
peso dei centocinquanta, e la griglia che ne risulta è diversa da quella che
si sarebbe ottenuta correggendo tutta la pila di seguito.

Il metodo funziona perché ogni compito si giudica senza guardare gli altri. Se
il voto di un compito dipendesse dagli altri compiti della stessa pila, per
esempio dalla media della pila, tre pile darebbero tre medie diverse, e le
proposte messe insieme non sarebbero più quelle di una persona sola.

Ogni ritocco della griglia, inoltre, nasce ora da trecento compiti, e non dai
cento che vede un solo insegnante: un compito strano capitato nella pila lo
influenza di meno, e poiché la media è più affidabile il ritocco si può fare
un po’ più deciso.

Le GPU fanno lo stesso: ognuna elabora la sua fetta di esempi, poi tutte
mettono in comune i gradienti, ne calcolano la media e si aggiornano allo
stesso modo. La riunione ha un nome tecnico, *all-reduce*, e richiede tempo:
se gli insegnanti passano più tempo a riunirsi che a correggere, dividersi il
lavoro non conviene più.
`````

`````{tab} Superiore
Consideriamo $R$ repliche e un batch suddiviso in fette, una per replica. Ogni
replica $r$ calcola $\nabla_\theta \mathcal{L}_r$ sulla propria fetta, e
l’all-reduce calcola

$$
\nabla_\theta \mathcal{L} = \frac{1}{R} \sum_{r=1}^{R} \nabla_\theta \mathcal{L}_r,
$$

dove $\mathcal{L}_r$ è la loss media sulla fetta della replica $r$. [Se le
fette hanno la stessa dimensione, questa media è il gradiente sull'intero
batch, a meno degli arrotondamenti]{.pt-matita}: cambia solo chi esegue il
calcolo. L'uguaglianza richiede però che la loss sia una media di termini, uno
per esempio, e che nessuno strato accoppi gli esempi del batch. In
particolare, non vale con la batch normalization, che calcola le sue
statistiche sulla sola fetta (a meno di usare `SyncBatchNorm`), né con le loss
che usano gli altri esempi come negativi, come quelle contrastive, perché ogni
replica vede solo i negativi della propria fetta.

L'implementazione standard è `DistributedDataParallel` (DDP), con un processo
per GPU e comunicazione NCCL. L'all-reduce viene eseguito *durante* il
backward, a pacchetti di gradienti (*bucket*), così che comunicazione e calcolo
si sovrappongano. Il batch efficace diventa $R$ volte quello di una singola
replica, quindi al crescere di $R$ va adattato il learning rate, con le regole
di scalatura della {doc}`sezione sul replicare un paper <replicare-un-paper>`.

Il vecchio `DataParallel` (un processo unico con più thread) sopravvive nei
tutorial, ma la documentazione stessa lo sconsiglia. A renderlo superato sono
il GIL di Python, per cui un solo thread alla volta esegue bytecode (come si è
visto fra le {doc}`basi di Python </Python/basi>`), e il carico sbilanciato
sulla GPU 0. DDP, invece, avvia un processo per GPU, e ciascun
processo ha il suo GIL.
`````

In PyTorch il parallelismo dati si realizza con **DDP**, da
`DistributedDataParallel`. Per usarlo non occorre tanto imparare una libreria
quanto seguire uno schema: un programma scritto così non si lancia con
`python`, ma con un programma di avvio, `torchrun`, che fa partire un processo
per ogni GPU e comunica a ciascuno il suo numero d'ordine.

```{code-block} python
:class: pt-non-eseguibile

# SCHEMA, si lancia con: torchrun --nproc_per_node=4 addestra.py
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

dist.init_process_group("nccl")                 # collega i 4 processi
rank = int(os.environ["LOCAL_RANK"])            # chi sono io? (0, 1, 2 o 3)
torch.cuda.set_device(rank)

model = DDP(model.to(rank), device_ids=[rank])  # replica sincronizzata

sampler = DistributedSampler(train_data)        # a ognuno la sua fetta
loader = DataLoader(train_data, batch_size=64, sampler=sampler)

for epoca in range(epoche):
    sampler.set_epoch(epoca)                    # rimescola in modo coordinato
    for X, y in loader:
        ...                                     # il corpo del ciclo e' quello
                                                # di sempre: l'all-reduce
                                                # avviene da solo dentro
                                                # loss.backward()
dist.destroy_process_group()
```

Il corpo del ciclo non cambia: DDP intercetta il `backward()` e vi inserisce la
media dei gradienti, mentre tutto il resto (loss, ottimizzatore, precisione
mista) è il codice che già conosci.

Cambia invece ciò che sta attorno al ciclo. I dati vanno spostati sul
dispositivo del proprio processo. Log e checkpoint si scrivono da un processo
solo, di solito il primo (quello con `rank` uguale a 0). Infine una metrica
calcolata nel ciclo (la loss media, l'accuratezza di validazione) vale
soltanto per la fetta di quel processo, quindi va messa in comune con
`dist.all_reduce` prima di riportarla.

## Partire col piede giusto: `nn.init`

Le tecniche viste finora riducono il tempo di ogni passo dell'addestramento.
Resta da ridurre il numero di passi necessari, che dipende fra l'altro dai
valori da cui partono i pesi.

Prima dell'addestramento i pesi di una rete sono numeri estratti a caso, e la
domanda è *quanto* debbano essere grandi. Se sono troppo piccoli, il segnale
che entra nella rete si smorza attraversando gli strati e dall'ultimo esce
quasi nullo; con lui si smorzano anche i gradienti che tornano indietro, e
l'addestramento stenta a partire. Se sono troppo grandi succede il contrario:
segnale e gradienti crescono strato dopo strato, fino a esplodere.

Le due inizializzazioni classiche sono quella di **Glorot** (detta anche
Xavier, dal nome di battesimo dell'autore) {cite}`glorot2010understanding` e
quella di **He** (da Kaiming He) {cite}`he2015delving`. Entrambe fissano la
varianza dei pesi in base al numero di collegamenti dello strato. In formula,
la varianza vale $2/(n_{\text{in}} + n_{\text{out}})$ per Glorot e
$2/n_{\text{in}}$ per He, dove $n_{\text{in}}$ e $n_{\text{out}}$ sono il
numero di ingressi e il numero di uscite dello strato. Più ingressi ha uno
strato, più piccoli devono essere i suoi pesi, perché la somma di tanti
contributi deve restare della stessa grandezza.

L'inizializzazione di Glorot è pensata per le attivazioni simmetriche attorno
allo zero, come la tangente iperbolica, che trattano allo stesso modo i valori
positivi e quelli negativi. Quella di He è pensata per la ReLU, che porta a
zero i valori negativi e quindi lascia passare circa metà del segnale; per
compensare, raddoppia la varianza. Con tanti ingressi quante uscite, infatti,
He dà $2/n_{\text{in}}$ e Glorot $1/n_{\text{in}}$. La {doc}`sezione
sull'inizializzazione </DeepLearning/ottimizzazione-regolarizzazione>` ne
presenta la derivazione; qui vediamo come si applicano.

[I default di PyTorch non sono né l'inizializzazione di Glorot né quella di
He, benché si legga spesso il contrario]{.pt-matita}. Per `nn.Linear`, ad
esempio, il default è una variante uniforme ereditata dal vecchio Torch, che
estrae i pesi a caso fra $-1/\sqrt{n_{\text{in}}}$ e
$+1/\sqrt{n_{\text{in}}}$. Nel sorgente di `nn.Linear` compare
`kaiming_uniform_` con `a=math.sqrt(5)`, che nonostante il nome produce
questa distribuzione uniforme.

Prendiamo uno strato da mille ingressi. Poiché $\sqrt{1000}$ vale circa
$31{,}6$, i pesi nascono tutti fra $-0{,}032$ e $+0{,}032$: sono piccoli, e
più piccoli di quelli di He. La loro dispersione attorno allo zero, cioè la
varianza, vale $1/(3n_{\text{in}})$, un sesto dei $2/n_{\text{in}}$ di He.
L'ampiezza è la radice quadrata della varianza, quindi in una pila di strati
con la ReLU il segnale perde a ogni strato un fattore $\sqrt{6} \approx 2{,}4$
in ampiezza (trascurando i bias). Dopo tre strati l'uscita è già circa
quindici volte più piccola che con He ($6^{3/2} \approx 14{,}7$), e in una
rete profonda, dove il fattore si moltiplica a ogni strato, il segnale
svanisce. In questo caso un'inizializzazione esplicita diventa necessaria.

Le inizializzazioni già implementate si trovano in `torch.nn.init`, e i loro
nomi finiscono tutti con un trattino basso: con questa convenzione PyTorch
indica le funzioni che modificano direttamente il tensore che ricevono,
invece di restituirne uno nuovo.

```python
from torch import nn

def inizializza(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # ricetta He
        nn.init.zeros_(m.bias)

model.apply(inizializza)   # applica la funzione a ogni sotto-modulo
```

Il metodo `apply()` visita ricorsivamente tutti i sotto-moduli e passa
ciascuno alla funzione, dove l’`if isinstance` fa da filtro: in questo modo
solo gli strati `nn.Linear` ricevono l'inizializzazione di He (`kaiming`, dal
suo nome di battesimo). Lo stesso schema serve per qualunque intervento mirato
sui pesi di una rete già costruita.

## E chi non ha otto GPU?

Per imparare non serve un *cluster*, cioè un gruppo di computer collegati che
lavorano insieme: AlexNet, del resto, girava su due schede da videogiocatori
dentro un PC. Chi ha una sola GPU, o nessuna, può ridurre i tempi con
interventi più modesti e più accessibili:

- Riempi la GPU: aumenta il `batch_size` finché la memoria basta (quando non
  basta più, PyTorch segnala un errore di *out of memory*, e allora si abbassa
  il valore e si riprova). Una GPU mezza vuota spreca tempo; un batch più
  grande, però, cambia anche l'ottimizzazione, e il learning rate va
  ricontrollato con le regole della {doc}`sezione sul replicare un paper
  <replicare-un-paper>`.
- Rifornisci la GPU: se la scheda è poco utilizzata, il collo di bottiglia è
  spesso la catena dei dati, non il calcolo. Nel `DataLoader`, `num_workers`
  (al massimo pari al numero di core del processore, che si ottiene con
  `os.cpu_count()`) fa preparare i batch in parallelo mentre la GPU lavora, e
  `pin_memory=True` accelera il trasferimento.
- Usa la precisione mista anche su una scheda piccola: tutte le GeForce RTX
  hanno i tensor core, e su una GPU da videogiocatori quelle cinque righe danno
  spesso il guadagno più grande in rapporto al codice che richiedono.
- Se non hai una GPU, Google Colab ne offre una gratuitamente, con limiti di
  tempo e di disponibilità. Gli esempi che usano una scheda sola funzionano
  anche lì; lo schema DDP, che ne richiede più d'una, no.

[Prima di ogni ottimizzazione, a ogni scala, bisogna misurare]{.pt-matita}. Un
cronometro attorno a un'epoca, con `time.perf_counter()`, dà il tempo totale,
e un'epoca è abbastanza lunga perché il riscaldamento incida poco. Su una
scheda grafica, però, prima di leggere il cronometro bisogna sincronizzare la
coda asincrona. Il profilatore, infine, mostra come quel tempo si distribuisce
fra le operazioni.

Il comando `nvidia-smi`, lanciato nel terminale mentre l'addestramento è in
corso, mostra in `GPU-Util` la percentuale di tempo in cui la scheda ha
eseguito almeno un'operazione. Questa percentuale può essere vicina al cento
per cento anche quando lavora soltanto una piccola parte dei circuiti: dice
quindi se la scheda è ferma, non quanto è occupata.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Dal punto di vista dell'hardware, i calcoli di una rete neurale sono quasi
  soltanto moltiplicazioni fra tabelle di numeri: milioni di operazioni
  identiche e in gran parte indipendenti. È il lavoro ideale per una scheda
  grafica, che ha migliaia di manovali invece di pochi operai molto
  qualificati, purché i numeri le arrivino abbastanza in fretta.
- La precisione mista usa numeri corti dove bastano e numeri lunghi dove
  servono. Nelle operazioni in cui il tempo serve soprattutto a spostare numeri
  si ottiene quasi il doppio della velocità, con pochi svantaggi, e sulle
  schede con i tensor core il guadagno è ancora maggiore. L'unico punto debole
  sono i numeri piccolissimi, e per questi c'è una lente d'ingrandimento
  apposta.
- Un cronometro attorno a un calcolo su GPU misura il tempo necessario ad
  accodarlo: per misurare quello vero bisogna aspettare che la scheda abbia
  finito. In quali operazioni si spende il tempo lo dice un profilatore.
- `torch.compile` legge il modello tutto insieme e riorganizza i passaggi.
  Conviene sugli addestramenti lunghi e non sugli assaggi, perché studiare la
  ricetta richiede tempo, e su un modello minuscolo questo tempo può superare
  quello risparmiato.
- Se le schede sono più d'una, ognuna prende una fetta del vassoio, e alla
  fine tutte mettono in comune le correzioni e ne calcolano la media. Il corpo
  del ciclo di addestramento non cambia, e il metodo funziona finché le fette
  sono uguali e il giudizio su un esempio non dipende dagli altri.
- Contano anche i valori da cui partono i pesi: se sono troppo piccoli il
  segnale si spegne attraversando la rete, se sono troppo grandi esplode. Per
  sceglierli ci sono inizializzazioni già pronte.
- Su una macchina sola i tempi si riducono in tre modi: riempire la scheda,
  rifornirla di dati, usare i numeri corti. Prima di tutto bisogna misurare,
  per non ottimizzare alla cieca.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- I calcoli delle reti neurali sono soprattutto prodotti fra matrici, con $MN$
  componenti indipendenti, ciascuna somma di $K$ prodotti: un lavoro ideale per
  le migliaia di core semplici di una GPU, purché la banda di memoria li tenga
  riforniti. Il deep learning moderno nasce dall'incontro fra questo tipo di
  calcolo e questo hardware {cite}`krizhevsky2012imagenet`.
- La precisione mista {cite}`micikevicius2018mixed` usa 16 bit dove bastano e
  32 dove servono: con `autocast` e `GradScaler` (oppure con `bfloat16` senza
  scaler) si ottiene un guadagno quasi senza svantaggi su qualunque GPU con
  tensor core. Quali operazioni restano in `float32` dipende dal dispositivo.
- Le chiamate CUDA sono asincrone: per cronometrare si chiama
  `torch.cuda.synchronize()` prima e dopo il blocco, e il tempo di ogni
  operazione lo fornisce `torch.profiler`. Il valore `GPU-Util` di
  `nvidia-smi` misura la frazione di tempo in cui almeno un kernel è in
  esecuzione, non l'occupazione della scheda.
- `torch.compile` (PyTorch 2.0) fonde i kernel con una sola riga di codice:
  conviene su modelli grandi e addestramenti lunghi, non sugli esperimenti
  brevi, dove il modello compilato può risultare più lento dell'esecuzione
  eager. I *graph break* ne riducono l'efficacia, e le forme che cambiano
  richiedono ricompilazioni, che `dynamic=True` cerca di evitare.
- Il parallelismo dati replica il modello su ogni GPU, suddivide il batch e
  calcola la media dei gradienti con l’all-reduce. L'implementazione standard è
  `DistributedDataParallel`, lanciato con `torchrun`, e il corpo del ciclo non
  cambia. La media dei gradienti delle fette coincide con il gradiente del
  batch solo se le fette hanno la stessa dimensione e nessuno strato accoppia
  gli esempi (quindi non con la batch normalization, né con le loss
  contrastive); log, checkpoint e metriche vanno scritti tenendo conto del
  `rank`.
- `nn.init`, insieme ad `apply()`, permette di applicare le inizializzazioni di
  Glorot e di He (`kaiming_normal_`), che la {doc}`sezione
  sull'inizializzazione </DeepLearning/ottimizzazione-regolarizzazione>`
  motiverà; il default di `nn.Linear` non è nessuna delle due.
- Su una macchina sola contano `batch_size`, `num_workers` e la precisione
  mista, ma prima di tutto il cronometro: il riscaldamento resta fuori dalla
  misura, e si prende il minimo di più ripetizioni, non la prima.
```
`````

Ora hai tutti gli strumenti per rendere veloce un addestramento. C'è però una
riga che hai usato senza guardarci dentro: `.to(device)`, quella che sposta il
modello e i dati sulla scheda grafica. Funziona e cambia i tempi di un
addestramento, ma finora ne hai visto il perché, non il come. Il
{doc}`capitolo su GPU e calcolo parallelo </GPU/overview>` lo mostra
dall'interno.