---
titolo_ricerca: "Transformer: quando l'attenzione basta da sola"
descrizione: "Come funziona il Transformer, l'architettura di Attention Is All
  You Need: leggere una frase tutta insieme con la sola attenzione, senza RNN."
---
# Transformer: quando l'attenzione basta

```{image} ../figures/aperture/transformers.png
:class: pt-apertura only-light
:width: 100%
:alt: Una fila di tessere da cui partono archi che collegano ogni tessera a tutte le altre.
```

```{image} ../figures/aperture/transformers-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una fila di tessere da cui partono archi che collegano ogni tessera a tutte le altre.
```

Nel giugno del 2017 otto ricercatori, tutti passati per Google Brain e Google
Research, pubblicano un articolo con un titolo che sembra una battuta,
*Attention Is All You Need* {cite}`vaswani2017attention`. Il titolo vuol dire
«l'attenzione è tutto ciò che serve», ed è un'eco di *All You Need Is Love*
dei Beatles. L'articolo presenta una nuova architettura di rete neurale, il
**Transformer**, fondata sulla scommessa che l'attenzione, usata fino ad
allora come elemento accessorio, basti da sola.

Dall'architettura restano così esclusi i due componenti con cui si costruivano
le reti per le sequenze. Uno è la ricorrenza delle RNN, che leggono una parola
alla volta e conservano un riassunto di ciò che hanno già letto. L'altro è la
convoluzione, che applica filtri limitati alle posizioni vicine ed è descritta
nella {doc}`sezione sulle reti
convoluzionali </DeepLearning/reti-convoluzionali>`. Gli autori hanno vinto la
scommessa: oggi il Transformer è l'architettura di quasi tutti i grandi modelli
linguistici, e la «T» di GPT, la sigla che compare anche nel nome di ChatGPT,
sta per Transformer.

## Il problema: leggere una frase tutta insieme

Il Transformer mantiene la {doc}`rappresentazione
del testo </NaturalLanguageProcessing/rappresentare-testo>` introdotta nel
capitolo sul Natural Language Processing, ma cambia l'architettura che la
elabora. Le reti ricorrenti, che il Transformer sostituisce, riassumono il
passato della sequenza in uno stato e lo aggiornano un passo alla volta. Lo
fanno anche le varianti LSTM e GRU, nelle quali i cancelli (*gate*) decidono
che cosa conservare e che cosa dimenticare. Da questo modo di procedere
derivano due limiti strutturali. Il primo riguarda le dipendenze a lungo
termine, perché per collegare due parole lontane l'informazione deve
attraversare tutti i passi intermedi, e lungo il percorso si degrada. Il
secondo è il vincolo sequenziale: il passo $t$ non può cominciare finché il
passo $t-1$ non è finito.

`````{tab} Elementare
Stai leggendo un romanzo attraverso una fessura che lascia vedere una parola
alla volta, e devi tenere a memoria tutto ciò che hai già letto. Dopo dieci
pagine, quanto ricordi della prima? Le reti ricorrenti hanno lo stesso
problema: sui testi lunghi il ricordo dell'inizio sbiadisce. Il taccuino della
LSTM aiuta molto, perché ci scrivi soltanto l'essenziale e cancelli il resto.
Ma il taccuino ha una pagina sola, e dopo molte aggiunte e cancellature, di
ciò che ci avevi annotato all'inizio resta sempre meno.

Il secondo problema è la lettura in fila. Se il libro va letto una parola
dopo l'altra, non puoi farti aiutare: cento amici non lo leggono più in fretta
di te.

Il Transformer fa a meno della fessura, perché [guarda tutta la frase insieme e
per ogni parola decide a quali altre parole prestare attenzione]{.pt-matita}.
Nella frase "Il gatto nero salta sul muro", ad esempio, mentre elabora "salta"
può guardare direttamente "gatto" (chi salta?) senza passare da un riassunto
sbiadito. Poiché ogni parola viene elaborata insieme alle altre, il lavoro si
può dividere, e questa volta i cento amici servono davvero. È soprattutto
questa possibilità ad aver fatto crescere i modelli fino alle dimensioni di
oggi, e leggere un'intera biblioteca è diventato una questione di quanti amici
riesci a chiamare.

Dividere il lavoro, però, non lo riduce. Il costo sta nelle coppie di parole,
perché ogni parola guarda tutte le parole, compresa sé stessa: con dieci parole
gli sguardi sono cento, con cento parole diventano diecimila, e se la frase
raddoppia, il lavoro quadruplica. Su una frase nessuno se ne accorge, ma su un
romanzo intero questo lavoro pesa più di tutto il resto. È anche per questo che
si mette un limite alla quantità di testo che questi modelli possono tenere
davanti agli occhi in una volta.
`````

`````{tab} Superiore
In una RNN l'informazione che va dalla prima all'ultima parola di una sequenza
lunga $n$ attraversa $O(n)$ transizioni di stato. Lungo questo cammino il
segnale si degrada a causa del gradiente che svanisce, e le dipendenze a lungo
termine si perdono; LSTM e GRU mitigano questo limite, ma non lo eliminano. La
derivazione si trova nella {doc}`sezione sui modelli di sequenza
</NaturalLanguageProcessing/modelli-sequenza>`. La ricorrenza, inoltre, è
intrinsecamente sequenziale: il calcolo del passo $t$ richiede il risultato
del passo $t-1$, per cui in addestramento l'hardware parallelo (le GPU) resta
sottoutilizzato.

Nel Transformer, invece, [la self-attention collega ogni coppia di posizioni in
un solo passo]{.pt-matita}, con un cammino di lunghezza $O(1)$. Viene meno
anche il vincolo sequenziale, perché l'elaborazione di tutte le posizioni è un
prodotto tra matrici, parallelizzabile per costruzione. Questa proprietà, più
ancora del cammino breve, ha cambiato la scala dei modelli: addestrare su
corpora enormi è diventato una questione di hardware, non di architettura. A
questo vantaggio corrisponde però un costo quadratico nella lunghezza della
sequenza, analizzato nel {doc}`confronto coi modelli precedenti <confronti>`.
`````

## Dal meccanismo ai modelli

Dentro un Transformer ci sono prodotti fra matrici, una softmax,
normalizzazioni e piccole reti applicate a ogni posizione, disposti in un
ordine preciso. Per questo, su una frase di tre parole, tutti questi calcoli si
possono svolgere con carta e penna.

In questo capitolo seguiamo l'ordine dell'articolo del 2017. Si comincia dal
meccanismo di attenzione e dalla sua forma matriciale, e si prosegue con
l'architettura completa, cioè con il modo in cui i blocchi di attenzione si
combinano in una rete. Segue il confronto con i modelli precedenti, le reti
ricorrenti, compresi i punti in cui il Transformer è più debole. Si studia poi
l'attenzione mentre il modello genera un token alla volta: che cosa si
conserva da un passo al successivo, e con quale costo. Vengono infine due
esempi da eseguire.

Su questa architettura si fondano i modelli che si usano oggi, a cominciare
dalle famiglie GPT, BERT e T5 e dall'estensione alle immagini. Si passa poi a
una rete sola addestrata su cento lingue, che si può rifinire in inglese e
usare in italiano. Dei grandi modelli linguistici si vedono le leggi di scala,
la scelta della parola da scrivere e il modo di valutarli. Seguono i modelli a
esperti, che hanno moltissimi parametri ma per ogni parola ne usano una
piccola parte, i Loop Transformer, che ne hanno pochi e li usano più volte, e
il post-training, che trasforma un completatore di frasi in un assistente che
risponde. Dopo il retrieval, con cui un modello consulta dei documenti prima di
scrivere, il capitolo si chiude con le tendenze e i limiti.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il Transformer (Vaswani e colleghi, 2017, *Attention Is All You Need*)
  elimina sia la lettura in fila sia i filtri che guardano solo i vicini, e
  l'intera architettura poggia sull'attenzione.
- Affronta alla radice i due problemi delle reti che leggono una parola alla
  volta. Il primo è la perdita dei legami fra parole lontane (le dipendenze a
  lungo termine): ora ogni parola guarda direttamente ogni altra, e il ricordo
  dell'inizio non sbiadisce più lungo il percorso. Che il modello impari
  davvero quei legami, però, non è garantito: in uno studio, nel mettere
  d'accordo il verbo con un soggetto lontano, le LSTM hanno fatto meglio del
  Transformer. Il secondo è la lettura in fila: le parole si elaborano tutte
  insieme, il lavoro si divide come fra i cento amici di prima, e questi
  modelli si possono addestrare su macchine con migliaia di processori.
- Il costo nasce dalle coppie di parole, perché ogni parola guarda tutte le
  parole, e se la lunghezza del testo raddoppia, il lavoro quadruplica. È una
  delle ragioni per cui a questi modelli si mette un limite alla quantità di
  testo che possono tenere davanti agli occhi in una volta.
- Poiché il Transformer può crescere di pari passo con dati e macchine sempre
  più grandi, è diventato la base dei grandi modelli linguistici, e la «T» di
  GPT, di BERT e di ChatGPT sta per Transformer.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il Transformer (Vaswani et al., 2017, *Attention Is All You Need*)
  sostituisce la ricorrenza e la convoluzione con la self-attention. La
  Tabella 1 dell'articolo quantifica il vantaggio: il cammino massimo fra due
  posizioni qualsiasi scende da $O(n)$, in uno strato ricorrente, a $O(1)$.
  Secondo gli autori, cammini più corti rendono più facili da apprendere le
  dipendenze a lungo termine. È però un'ipotesi e non una garanzia, e infatti
  sull'accordo fra soggetto e verbo a distanza le LSTM hanno ottenuto risultati
  migliori {cite}`tran2018importance`.
- Con la ricorrenza viene meno anche il vincolo sequenziale: il numero di
  operazioni in serie passa da $O(n)$ a $O(1)$, per cui l'intera sequenza si
  elabora in parallelo e l'addestramento sfrutta l'hardware a molti core.
- Lo svantaggio compare nell'altra colonna della stessa tabella: il costo per
  strato è $O(n^2 \cdot d)$, dove $d$ è la dimensione delle rappresentazioni,
  ed è quindi quadratico nella lunghezza $n$ della sequenza. Anche la memoria
  per i punteggi è quadratica in $n$, ma vale $O(n^2)$, senza il fattore $d$.
  Questo calcolo ritorna nel {doc}`confronto coi modelli precedenti
  <confronti>` e nella sezione sull’{doc}`attenzione in pratica
  <attenzione-in-pratica>`.
- Su questa architettura poggiano i grandi modelli linguistici (GPT, BERT, T5),
  e a imporla è stata la capacità di scalare con i dati e con i parametri.
```

`````

